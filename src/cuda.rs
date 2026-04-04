//! CUDA → DMA-BUF export for NVDEC zero-copy pipeline.
//!
//! Dynamically loads `libcuda.so.1` at runtime via libloading. If the library
//! is unavailable or the driver doesn't support VMM DMA-BUF export, the NVDEC
//! zero-copy path is disabled and falls back to raw NV12 upload.
//!
//! The flow:
//! 1. GStreamer's nvh265dec/nvh264dec decodes to CUDAMemory
//! 2. We extract the CUDA device pointer via GStreamer's CUDA map flag
//! 3. Allocate exportable CUDA memory (VMM API) and copy NV12 data (GPU→GPU)
//! 4. Export as DMA-BUF fd via cuMemExportToShareableHandle
//! 5. Import into Vulkan via our existing DmaBufImporter

use std::ffi::c_void;
use std::os::fd::{FromRawFd, RawFd};
use std::ptr;
use std::sync::OnceLock;

use crate::VideoError;
use crate::dmabuf::DmaBufFrame;

// ── CUDA types ──────────────────────────────────────────────────────────────

type CUresult = i32;
type CUdeviceptr = u64;
type CUdevice = i32;
type CUcontext = *mut c_void;
type CUevent = *mut c_void;
type CUstream = *mut c_void;
type CUmemGenericAllocationHandle = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_MEM_ALLOCATION_TYPE_PINNED: u32 = 1;
const CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR: u32 = 1;
const CU_MEM_LOCATION_TYPE_DEVICE: u32 = 1;
const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: u32 = 3;
const CU_MEM_ALLOC_GRANULARITY_RECOMMENDED: u32 = 1;
const CU_MEMORYTYPE_DEVICE: u32 = 2;
const CU_EVENT_DISABLE_TIMING: u32 = 0x2;

/// GStreamer map flag for CUDA memory: GST_MAP_FLAG_LAST << 1
const GST_MAP_CUDA: u32 = (1u32 << 16) << 1;

// ── CUDA structs (must match C ABI layout) ──────────────────────────────────

#[repr(C)]
struct CUmemLocation {
    type_: u32,
    id: i32,
}

#[repr(C)]
struct CUmemAllocationProp {
    type_: u32,
    handle_types: u32,
    location: CUmemLocation,
    win32_handle: *const c_void,
    compression_type: u8,
    gpu_direct_rdma_capable: u8,
    usage: u16,
    _reserved: [u8; 4],
}

#[repr(C)]
struct CUmemAccessDesc {
    location: CUmemLocation,
    flags: u32,
}

#[repr(C)]
struct CudaMemcpy2D {
    src_x_in_bytes: usize,
    src_y: usize,
    src_memory_type: u32,
    // 4 bytes padding (repr(C))
    src_host: *const c_void,
    src_device: CUdeviceptr,
    src_array: *const c_void,
    src_pitch: usize,
    dst_x_in_bytes: usize,
    dst_y: usize,
    dst_memory_type: u32,
    // 4 bytes padding
    dst_host: *mut c_void,
    dst_device: CUdeviceptr,
    dst_array: *mut c_void,
    dst_pitch: usize,
    width_in_bytes: usize,
    height: usize,
}

// ── Loaded CUDA driver API ──────────────────────────────────────────────────

struct CudaDriver {
    _lib: libloading::Library,
    ctx_push: unsafe extern "C" fn(CUcontext) -> CUresult,
    ctx_pop: unsafe extern "C" fn(*mut CUcontext) -> CUresult,
    primary_ctx_retain: unsafe extern "C" fn(*mut CUcontext, CUdevice) -> CUresult,
    event_create: unsafe extern "C" fn(*mut CUevent, u32) -> CUresult,
    event_record: unsafe extern "C" fn(CUevent, CUstream) -> CUresult,
    event_synchronize: unsafe extern "C" fn(CUevent) -> CUresult,
    event_destroy: unsafe extern "C" fn(CUevent) -> CUresult,
    mem_get_granularity:
        unsafe extern "C" fn(*mut usize, *const CUmemAllocationProp, u32) -> CUresult,
    mem_create: unsafe extern "C" fn(
        *mut CUmemGenericAllocationHandle,
        usize,
        *const CUmemAllocationProp,
        u64,
    ) -> CUresult,
    mem_release: unsafe extern "C" fn(CUmemGenericAllocationHandle) -> CUresult,
    mem_addr_reserve:
        unsafe extern "C" fn(*mut CUdeviceptr, usize, usize, CUdeviceptr, u64) -> CUresult,
    mem_addr_free: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    mem_map: unsafe extern "C" fn(
        CUdeviceptr,
        usize,
        usize,
        CUmemGenericAllocationHandle,
        u64,
    ) -> CUresult,
    mem_unmap: unsafe extern "C" fn(CUdeviceptr, usize) -> CUresult,
    mem_set_access:
        unsafe extern "C" fn(CUdeviceptr, usize, *const CUmemAccessDesc, usize) -> CUresult,
    mem_export:
        unsafe extern "C" fn(*mut c_void, CUmemGenericAllocationHandle, u32, u64) -> CUresult,
    memcpy_2d: unsafe extern "C" fn(*const CudaMemcpy2D) -> CUresult,
}

unsafe impl Send for CudaDriver {}
unsafe impl Sync for CudaDriver {}

impl CudaDriver {
    fn load() -> Result<Self, String> {
        let lib = unsafe { libloading::Library::new("libcuda.so.1") }
            .map_err(|e| format!("failed to load libcuda.so.1: {e}"))?;

        macro_rules! sym {
            ($name:expr) => {
                *lib.get::<unsafe extern "C" fn()>($name)
                    .map_err(|e| format!("{}: {e}", String::from_utf8_lossy($name)))?
            };
        }

        // Call cuInit before anything else
        let cu_init: unsafe extern "C" fn(u32) -> CUresult =
            unsafe { std::mem::transmute(sym!(b"cuInit\0")) };
        let r = unsafe { cu_init(0) };
        if r != CUDA_SUCCESS {
            return Err(format!("cuInit failed: {r}"));
        }

        Ok(Self {
            ctx_push: unsafe { std::mem::transmute(sym!(b"cuCtxPushCurrent_v2\0")) },
            ctx_pop: unsafe { std::mem::transmute(sym!(b"cuCtxPopCurrent_v2\0")) },
            primary_ctx_retain: unsafe { std::mem::transmute(sym!(b"cuDevicePrimaryCtxRetain\0")) },
            event_create: unsafe { std::mem::transmute(sym!(b"cuEventCreate\0")) },
            event_record: unsafe { std::mem::transmute(sym!(b"cuEventRecord\0")) },
            event_synchronize: unsafe { std::mem::transmute(sym!(b"cuEventSynchronize\0")) },
            event_destroy: unsafe { std::mem::transmute(sym!(b"cuEventDestroy_v2\0")) },
            mem_get_granularity: unsafe {
                std::mem::transmute(sym!(b"cuMemGetAllocationGranularity\0"))
            },
            mem_create: unsafe { std::mem::transmute(sym!(b"cuMemCreate\0")) },
            mem_release: unsafe { std::mem::transmute(sym!(b"cuMemRelease\0")) },
            mem_addr_reserve: unsafe { std::mem::transmute(sym!(b"cuMemAddressReserve\0")) },
            mem_addr_free: unsafe { std::mem::transmute(sym!(b"cuMemAddressFree\0")) },
            mem_map: unsafe { std::mem::transmute(sym!(b"cuMemMap\0")) },
            mem_unmap: unsafe { std::mem::transmute(sym!(b"cuMemUnmap\0")) },
            mem_set_access: unsafe { std::mem::transmute(sym!(b"cuMemSetAccess\0")) },
            mem_export: unsafe { std::mem::transmute(sym!(b"cuMemExportToShareableHandle\0")) },
            memcpy_2d: unsafe { std::mem::transmute(sym!(b"cuMemcpy2DUnaligned_v2\0")) },
            _lib: lib,
        })
    }
}

// ── CudaDmaBufExporter ─────────────────────────────────────────────────────

pub(crate) struct CudaDmaBufExporter {
    driver: &'static CudaDriver,
    ctx: CUcontext,
    device_id: i32,
    granularity: usize,
    /// Reusable CUDA event for scoped synchronization (avoids full context drain).
    event: CUevent,
}

unsafe impl Send for CudaDmaBufExporter {}

/// Lazy-init singleton for CUDA driver.
fn cuda_driver() -> Option<&'static CudaDriver> {
    static DRIVER: OnceLock<Option<CudaDriver>> = OnceLock::new();
    DRIVER
        .get_or_init(|| match CudaDriver::load() {
            Ok(d) => {
                log::info!("cuda: driver loaded");
                Some(d)
            }
            Err(e) => {
                log::warn!("cuda: driver unavailable: {e}");
                None
            }
        })
        .as_ref()
}

impl CudaDmaBufExporter {
    pub fn new() -> Result<Self, VideoError> {
        let driver = cuda_driver()
            .ok_or_else(|| VideoError::VulkanImport("CUDA driver not available".into()))?;

        let device_id: i32 = 0;
        let mut ctx: CUcontext = ptr::null_mut();
        check(
            unsafe { (driver.primary_ctx_retain)(&mut ctx, device_id) },
            "cuDevicePrimaryCtxRetain",
        )?;

        // Query allocation granularity
        check(unsafe { (driver.ctx_push)(ctx) }, "cuCtxPushCurrent")?;

        let prop = alloc_prop(device_id);
        let mut granularity: usize = 0;
        let r = check(
            unsafe {
                (driver.mem_get_granularity)(
                    &mut granularity,
                    &prop,
                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
                )
            },
            "cuMemGetAllocationGranularity",
        );

        r?;

        if granularity == 0 {
            let mut _discard: CUcontext = ptr::null_mut();
            let _ = unsafe { (driver.ctx_pop)(&mut _discard) };
            return Err(VideoError::VulkanImport("CUDA VMM granularity is 0".into()));
        }

        // Create a reusable event for scoped GPU synchronization.
        // CU_EVENT_DISABLE_TIMING avoids overhead of timestamp recording.
        let mut event: CUevent = ptr::null_mut();
        check(
            unsafe { (driver.event_create)(&mut event, CU_EVENT_DISABLE_TIMING) },
            "cuEventCreate",
        )?;

        let mut _discard: CUcontext = ptr::null_mut();
        let _ = unsafe { (driver.ctx_pop)(&mut _discard) };

        log::info!("cuda: exporter ready (granularity={granularity})");

        Ok(Self {
            driver,
            ctx,
            device_id,
            granularity,
            event,
        })
    }

    /// Export a CUDA NV12 frame as two DMA-BUF file descriptors (Y + UV planes).
    ///
    /// `dev_ptr` is the CUDA device pointer to the start of the NV12 buffer.
    /// After export, the CUDA VMM handle is released — the DMA-BUF fd keeps
    /// the GPU memory alive until Vulkan import consumes it.
    pub fn export_nv12(
        &self,
        dev_ptr: CUdeviceptr,
        width: u32,
        height: u32,
        y_stride: u32,
        uv_offset: usize,
        uv_stride: u32,
    ) -> Result<DmaBufFrame, VideoError> {
        let d = self.driver;

        check(unsafe { (d.ctx_push)(self.ctx) }, "cuCtxPushCurrent")?;
        let result = self.export_nv12_inner(dev_ptr, width, height, y_stride, uv_offset, uv_stride);
        let mut _discard: CUcontext = ptr::null_mut();
        let _ = unsafe { (d.ctx_pop)(&mut _discard) };

        result
    }

    fn export_nv12_inner(
        &self,
        dev_ptr: CUdeviceptr,
        width: u32,
        height: u32,
        y_stride: u32,
        uv_offset: usize,
        uv_stride: u32,
    ) -> Result<DmaBufFrame, VideoError> {
        // Export Y plane (R8, width x height)
        let (y_fd, y_alloc_size) = self.export_plane(
            dev_ptr,
            width as usize, // bytes per row (R8 = 1 byte/pixel)
            height as usize,
            y_stride as usize,
        )?;

        // Export UV plane (RG8, width/2 x height/2, but stride covers full width)
        let uv_width_bytes = width as usize; // RG8 = 2 bytes/pixel, width/2 pixels = width bytes
        let uv_height = (height / 2) as usize;
        let (uv_fd, uv_alloc_size) = match self.export_plane(
            dev_ptr + uv_offset as u64,
            uv_width_bytes,
            uv_height,
            uv_stride as usize,
        ) {
            Ok(result) => result,
            Err(e) => {
                // Clean up Y fd on failure
                unsafe { std::fs::File::from_raw_fd(y_fd) }; // drops → closes fd
                return Err(e);
            }
        };

        Ok(DmaBufFrame {
            fds: vec![y_fd, uv_fd],
            offsets: vec![0, 0],         // each fd starts at offset 0
            strides: vec![width, width], // tightly packed
            width,
            height,
            colorimetry: None, // Filled in by caller from GStreamer sample caps
            alloc_sizes: Some(vec![y_alloc_size, uv_alloc_size]),
            _keepalive: None,
        })
    }

    /// Allocate VMM, copy one plane from source, export as DMA-BUF fd, clean up VMM.
    /// Returns (fd, alloc_size) where alloc_size is the VMM allocation size (rounded to granularity).
    fn export_plane(
        &self,
        src_ptr: CUdeviceptr,
        width_bytes: usize,
        height: usize,
        src_pitch: usize,
    ) -> Result<(RawFd, u64), VideoError> {
        let d = self.driver;
        let dst_pitch = width_bytes; // tightly packed
        let total = dst_pitch * height;
        let alloc_size = align_up(total, self.granularity);

        let prop = alloc_prop(self.device_id);

        // 1. Create physical memory handle
        let mut handle: CUmemGenericAllocationHandle = 0;
        check(
            unsafe { (d.mem_create)(&mut handle, alloc_size, &prop, 0) },
            "cuMemCreate",
        )?;

        // From here on, we need to clean up on error
        let result = (|| -> Result<(RawFd, u64), VideoError> {
            // 2. Reserve virtual address space
            let mut va: CUdeviceptr = 0;
            check(
                unsafe { (d.mem_addr_reserve)(&mut va, alloc_size, self.granularity, 0, 0) },
                "cuMemAddressReserve",
            )?;

            // 3. Map physical to virtual
            check(
                unsafe { (d.mem_map)(va, alloc_size, 0, handle, 0) },
                "cuMemMap",
            )?;

            // 4. Set access
            let access = CUmemAccessDesc {
                location: CUmemLocation {
                    type_: CU_MEM_LOCATION_TYPE_DEVICE,
                    id: self.device_id,
                },
                flags: CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
            };
            check(
                unsafe { (d.mem_set_access)(va, alloc_size, &access, 1) },
                "cuMemSetAccess",
            )?;

            // 5. Copy data (2D to handle stride differences)
            let copy = CudaMemcpy2D {
                src_x_in_bytes: 0,
                src_y: 0,
                src_memory_type: CU_MEMORYTYPE_DEVICE,
                src_host: ptr::null(),
                src_device: src_ptr,
                src_array: ptr::null(),
                src_pitch,
                dst_x_in_bytes: 0,
                dst_y: 0,
                dst_memory_type: CU_MEMORYTYPE_DEVICE,
                dst_host: ptr::null_mut(),
                dst_device: va,
                dst_array: ptr::null_mut(),
                dst_pitch,
                width_in_bytes: width_bytes,
                height,
            };
            check(unsafe { (d.memcpy_2d)(&copy) }, "cuMemcpy2DUnaligned")?;

            // 6. Scoped synchronization via CUDA event (only waits for the copy
            //    above, not all pending CUDA work like cuCtxSynchronize would).
            check(
                unsafe { (d.event_record)(self.event, ptr::null_mut()) },
                "cuEventRecord",
            )?;
            check(
                unsafe { (d.event_synchronize)(self.event) },
                "cuEventSynchronize",
            )?;

            // 7. Export as DMA-BUF fd
            let mut fd: RawFd = -1;
            check(
                unsafe {
                    (d.mem_export)(
                        &mut fd as *mut RawFd as *mut c_void,
                        handle,
                        CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                        0,
                    )
                },
                "cuMemExportToShareableHandle",
            )?;

            // 8. Clean up CUDA side — DMA-BUF fd keeps the memory alive
            let _ = unsafe { (d.mem_unmap)(va, alloc_size) };
            let _ = unsafe { (d.mem_addr_free)(va, alloc_size) };
            // Note: we release the handle AFTER export. The DMA-BUF fd
            // holds a kernel reference to the physical memory.
            let _ = unsafe { (d.mem_release)(handle) };

            Ok((fd, alloc_size as u64))
        })();

        if result.is_err() {
            // Best-effort cleanup
            let _ = unsafe { (d.mem_release)(handle) };
        }

        result
    }
}

impl Drop for CudaDmaBufExporter {
    fn drop(&mut self) {
        let d = self.driver;
        unsafe {
            let _ = (d.ctx_push)(self.ctx);
            let _ = (d.event_destroy)(self.event);
            let mut _discard: CUcontext = ptr::null_mut();
            let _ = (d.ctx_pop)(&mut _discard);
        }
    }
}

// ── GStreamer CUDA memory extraction ────────────────────────────────────────

/// Frame info extracted from a CUDA-backed GStreamer sample.
pub(crate) struct CudaFrameInfo {
    pub dev_ptr: CUdeviceptr,
    pub width: u32,
    pub height: u32,
    pub y_stride: u32,
    pub uv_offset: usize,
    pub uv_stride: u32,
}

/// Try to extract CUDA frame info from a GStreamer sample.
///
/// Returns None if the sample doesn't contain CUDA memory.
pub(crate) fn extract_cuda_frame(sample: &gstreamer::Sample) -> Option<CudaFrameInfo> {
    let caps = sample.caps()?;
    let features = caps.features(0)?;

    if !features.contains("memory:CUDAMemory") {
        return None;
    }

    let video_info = gstreamer_video::VideoInfo::from_caps(caps).ok()?;
    let buffer = sample.buffer()?;
    let mem = buffer.peek_memory(0);

    // Map with GST_MAP_CUDA | GST_MAP_READ to get the device pointer.
    // When mapped with the CUDA flag, GstMapInfo.data is the CUdeviceptr.
    let dev_ptr = unsafe {
        let mut map_info: gstreamer::ffi::GstMapInfo = std::mem::zeroed();
        let flags = gstreamer::ffi::GST_MAP_READ | GST_MAP_CUDA;
        let ok = gstreamer::ffi::gst_memory_map(
            mem.as_ptr() as *mut gstreamer::ffi::GstMemory,
            &mut map_info,
            flags,
        );
        if ok == 0 {
            log::debug!("cuda: GST_MAP_CUDA mapping failed");
            return None;
        }
        let ptr = map_info.data as CUdeviceptr;
        gstreamer::ffi::gst_memory_unmap(
            mem.as_ptr() as *mut gstreamer::ffi::GstMemory,
            &mut map_info,
        );
        ptr
    };

    if dev_ptr == 0 {
        return None;
    }

    Some(CudaFrameInfo {
        dev_ptr,
        width: video_info.width(),
        height: video_info.height(),
        y_stride: video_info.stride()[0] as u32,
        uv_offset: video_info.offset()[1] as usize,
        uv_stride: video_info.stride()[1] as u32,
    })
}

// ── Helpers ─────────────────────────────────────────────────────────────────

fn alloc_prop(device_id: i32) -> CUmemAllocationProp {
    CUmemAllocationProp {
        type_: CU_MEM_ALLOCATION_TYPE_PINNED,
        handle_types: CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
        location: CUmemLocation {
            type_: CU_MEM_LOCATION_TYPE_DEVICE,
            id: device_id,
        },
        win32_handle: ptr::null(),
        compression_type: 0,
        gpu_direct_rdma_capable: 0,
        usage: 0,
        _reserved: [0; 4],
    }
}

fn align_up(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) & !(alignment - 1)
}

fn check(result: CUresult, op: &str) -> Result<(), VideoError> {
    if result == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(VideoError::VulkanImport(format!(
            "{op} failed: CUDA error {result}"
        )))
    }
}
