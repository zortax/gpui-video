use std::os::fd::RawFd;
use std::sync::Arc;

use ash::vk;

use crate::VideoError;
use crate::dmabuf::DmaBufFrame;

pub(crate) struct DmaBufImporter {
    device: Arc<wgpu::Device>,
}

impl DmaBufImporter {
    pub fn new(device: Arc<wgpu::Device>) -> Result<Self, VideoError> {
        unsafe {
            device
                .as_hal::<wgpu_hal::vulkan::Api>()
                .ok_or_else(|| VideoError::VulkanImport("not a Vulkan device".into()))?;
        }
        Ok(Self { device })
    }

    /// Import a DMA-BUF frame as two wgpu textures: Y plane (R8Unorm) and UV plane (Rg8Unorm).
    pub fn import(
        &self,
        frame: &DmaBufFrame,
    ) -> Result<(wgpu::Texture, wgpu::Texture), VideoError> {
        let y_alloc_size = frame.alloc_sizes.as_ref().map(|s| s[0]);
        let y_texture = self.import_plane(
            frame.fds[0],
            frame.width,
            frame.height,
            frame.offsets[0],
            frame.strides[0],
            wgpu::TextureFormat::R8Unorm,
            "dmabuf_y_plane",
            y_alloc_size,
        )?;

        let uv_fd = if frame.fds.len() > 1 {
            frame.fds[1]
        } else {
            frame.fds[0]
        };

        let uv_alloc_size = frame.alloc_sizes.as_ref().map(|s| s[1]);
        let uv_texture = self.import_plane(
            uv_fd,
            frame.width / 2,
            frame.height / 2,
            frame.offsets[1],
            frame.strides[1],
            wgpu::TextureFormat::Rg8Unorm,
            "dmabuf_uv_plane",
            uv_alloc_size,
        )?;

        Ok((y_texture, uv_texture))
    }

    fn import_plane(
        &self,
        fd: RawFd,
        width: u32,
        height: u32,
        offset: u32,
        stride: u32,
        format: wgpu::TextureFormat,
        label: &str,
        alloc_size_hint: Option<u64>,
    ) -> Result<wgpu::Texture, VideoError> {
        let hal_texture = unsafe {
            self.device
                .as_hal::<wgpu_hal::vulkan::Api>()
                .ok_or_else(|| VideoError::VulkanImport("not a Vulkan device".into()))?
                .import_external_plane(
                    fd,
                    width,
                    height,
                    offset,
                    stride,
                    format,
                    label,
                    alloc_size_hint,
                )?
        };

        let wgpu_desc = wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };

        Ok(unsafe {
            self.device
                .create_texture_from_hal::<wgpu_hal::vulkan::Api>(hal_texture, &wgpu_desc)
        })
    }
}

/// Extension trait for importing external memory planes as Vulkan textures.
trait VulkanExternalImport {
    unsafe fn import_external_plane(
        &self,
        fd: RawFd,
        width: u32,
        height: u32,
        offset: u32,
        stride: u32,
        format: wgpu::TextureFormat,
        label: &str,
        alloc_size_hint: Option<u64>,
    ) -> Result<wgpu_hal::vulkan::Texture, VideoError>;
}

impl VulkanExternalImport for wgpu_hal::vulkan::Device {
    unsafe fn import_external_plane(
        &self,
        fd: RawFd,
        width: u32,
        height: u32,
        _offset: u32,
        _stride: u32,
        format: wgpu::TextureFormat,
        label: &str,
        alloc_size_hint: Option<u64>,
    ) -> Result<wgpu_hal::vulkan::Texture, VideoError> {
        let raw_device = self.raw_device();
        let vk_format = wgpu_to_vk_format(format);

        // CUDA-exported fds use OPAQUE_FD (same-vendor CUDA↔Vulkan interop).
        // Native DMA-BUFs (VA-API, DRM) use DMA_BUF_EXT.
        let is_cuda = alloc_size_hint.is_some();
        let handle_type = if is_cuda {
            vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD
        } else {
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT
        };

        let mut external_memory_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(handle_type);

        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_format)
            .extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::LINEAR)
            .usage(vk::ImageUsageFlags::SAMPLED)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_memory_info);

        let image = unsafe { raw_device.create_image(&image_info, None) }
            .map_err(|e| VideoError::VulkanImport(format!("vkCreateImage: {e}")))?;

        let mem_requirements = unsafe { raw_device.get_image_memory_requirements(image) };

        let compatible_types = mem_requirements.memory_type_bits;
        if compatible_types == 0 {
            unsafe { raw_device.destroy_image(image, None) };
            return Err(VideoError::VulkanImport(
                "no compatible memory type for external import".into(),
            ));
        }

        let alloc_size = match alloc_size_hint {
            Some(size) => size.max(mem_requirements.size),
            None => {
                let dmabuf_size = dmabuf_fd_size(fd).unwrap_or(mem_requirements.size);
                dmabuf_size.max(mem_requirements.size)
            }
        };

        // Try each compatible memory type until one works.
        // Always dup() the fd because vkAllocateMemory with ImportMemoryFdInfoKHR
        // consumes it on success (and some drivers consume it on failure too).
        // The caller is responsible for closing the original fd.
        let mut last_err = None;
        let mut bits = compatible_types;
        while bits != 0 {
            let mem_type_index = bits.trailing_zeros();
            bits &= !(1 << mem_type_index);

            let attempt_fd = unsafe { libc::dup(fd) };
            if attempt_fd < 0 {
                continue;
            }

            let mut import_fd_info = vk::ImportMemoryFdInfoKHR::default()
                .handle_type(handle_type)
                .fd(attempt_fd);

            let mut dedicated_info = vk::MemoryDedicatedAllocateInfo::default().image(image);

            let alloc_info = vk::MemoryAllocateInfo::default()
                .allocation_size(alloc_size)
                .memory_type_index(mem_type_index)
                .push_next(&mut import_fd_info)
                .push_next(&mut dedicated_info);

            match unsafe { raw_device.allocate_memory(&alloc_info, None) } {
                Ok(memory) => match unsafe { raw_device.bind_image_memory(image, memory, 0) } {
                    Ok(()) => {
                        log::debug!(
                            "external import: handle={:?}, type={mem_type_index}, \
                                 alloc_size={alloc_size}, mem_req={}",
                            handle_type,
                            mem_requirements.size
                        );

                        let hal_desc = wgpu_hal::TextureDescriptor {
                            label: Some(label),
                            size: wgpu::Extent3d {
                                width,
                                height,
                                depth_or_array_layers: 1,
                            },
                            mip_level_count: 1,
                            sample_count: 1,
                            dimension: wgpu::TextureDimension::D2,
                            format,
                            usage: wgpu_types::TextureUses::RESOURCE,
                            memory_flags: wgpu_hal::MemoryFlags::empty(),
                            view_formats: vec![],
                        };

                        let raw_device_clone = raw_device.clone();
                        let drop_callback: wgpu_hal::DropCallback = Box::new(move || unsafe {
                            raw_device_clone.destroy_image(image, None);
                            raw_device_clone.free_memory(memory, None);
                        });

                        return Ok(unsafe {
                            self.texture_from_raw(
                                image,
                                &hal_desc,
                                Some(drop_callback),
                                wgpu_hal::vulkan::TextureMemory::External,
                            )
                        });
                    }
                    Err(e) => {
                        unsafe { raw_device.free_memory(memory, None) };
                        last_err = Some(format!("vkBindImageMemory(type={mem_type_index}): {e}"));
                    }
                },
                Err(e) => {
                    last_err = Some(format!(
                        "vkAllocateMemory(type={mem_type_index}, size={alloc_size}): {e}"
                    ));
                }
            }
        }

        unsafe { raw_device.destroy_image(image, None) };
        Err(VideoError::VulkanImport(format!(
            "all memory types failed (handle={handle_type:?}, compatible=0x{compatible_types:x}): {}",
            last_err.unwrap_or_default()
        )))
    }
}

/// Query the size of a DMA-BUF fd via lseek.
fn dmabuf_fd_size(fd: RawFd) -> Option<u64> {
    unsafe {
        let size = libc::lseek(fd, 0, libc::SEEK_END);
        if size < 0 {
            return None;
        }
        libc::lseek(fd, 0, libc::SEEK_SET);
        Some(size as u64)
    }
}

fn wgpu_to_vk_format(format: wgpu::TextureFormat) -> vk::Format {
    match format {
        wgpu::TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        wgpu::TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        wgpu::TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        wgpu::TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        _ => panic!("unsupported texture format for DMA-BUF import: {format:?}"),
    }
}
