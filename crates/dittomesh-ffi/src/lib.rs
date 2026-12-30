//! Zero-copy C ABI implementation matching `include/dittomesh.h`.
//!
//! Designed for zero-overhead consumption by:
//! - Kotlin JVM via Java 21+ FFM (`java.lang.foreign.MemorySegment`)
//! - Kotlin Native via `cinterop`
//! - C/C++ or Rust hosts (`moonshine` / `dittoCAD`)

#![allow(clippy::missing_safety_doc)]

mod failure;
#[cfg(not(target_arch = "wasm32"))]
mod told_allocator;
mod dittomat_ffi;
mod layer_filters_ffi;
mod layer_pixels_ffi;
mod layer_steps_ffi;
mod mask_effects_ffi;
mod mat_graph_ffi;
#[cfg(not(target_arch = "wasm32"))]
mod gpu_ffi;

use std::slice;

use dittomesh_core::{
    AttrDomain, AutoMaskFlags, BoneMat3x4, BooleanOp, BrushAlpha, BrushKind, BrushParams,
    ClothForceKind, ColorFilterKind, DabResult, DirtyRange, DualQuat, EditResult, FalloffCurve,
    Mesh, MeshFilterKind, MeshMode, MoonshineVertex48, Scene, SculptPrimitiveKind, SymmetryFlags,
    TriangulateMethod, io, primitives, skin::SkinData, zig_abi_version,
};

pub const DM_ABI_VERSION: u32 = 1;
pub const DM_INVALID_MESH_ID: u64 = 0;
pub const DM_NO_HIT: u32 = 0xFFFF_FFFF;

std::thread_local! {
    static LAST_ERROR: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

fn set_last_error(msg: impl Into<String>) {
    let text = msg.into();
    let _ = LAST_ERROR.try_with(|e| {
        if let Ok(mut slot) = e.try_borrow_mut() {
            *slot = text;
        }
    });
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|e| {
        if let Ok(mut slot) = e.try_borrow_mut() {
            slot.clear();
        }
    });
}

trait FfiFallback {
    fn ffi_fallback() -> Self;
}

impl FfiFallback for () {
    #[inline]
    fn ffi_fallback() -> Self {}
}
impl FfiFallback for u32 {
    #[inline]
    fn ffi_fallback() -> Self { 0 }
}
impl FfiFallback for i32 {
    #[inline]
    fn ffi_fallback() -> Self { 0 }
}
impl FfiFallback for u64 {
    #[inline]
    fn ffi_fallback() -> Self { 0 }
}
impl FfiFallback for u16 {
    #[inline]
    fn ffi_fallback() -> Self { 0 }
}
impl FfiFallback for usize {
    #[inline]
    fn ffi_fallback() -> Self { 0 }
}
impl FfiFallback for f32 {
    #[inline]
    fn ffi_fallback() -> Self { 0.0 }
}
impl<T> FfiFallback for *mut T {
    #[inline]
    fn ffi_fallback() -> Self { std::ptr::null_mut() }
}
impl<T> FfiFallback for *const T {
    #[inline]
    fn ffi_fallback() -> Self { std::ptr::null() }
}
impl FfiFallback for EditResult {
    #[inline]
    fn ffi_fallback() -> Self { Self::default() }
}
impl FfiFallback for DabResult {
    #[inline]
    fn ffi_fallback() -> Self { Self::default() }
}
impl FfiFallback for DmCadFaceRef {
    #[inline]
    fn ffi_fallback() -> Self { Self::default() }
}
impl FfiFallback for DmLineClosest {
    #[inline]
    fn ffi_fallback() -> Self { Self::default() }
}
impl FfiFallback for DmRayHit {
    #[inline]
    fn ffi_fallback() -> Self {
        Self { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Self::default() }
    }
}
impl FfiFallback for DmSceneRayHit {
    #[inline]
    fn ffi_fallback() -> Self {
        Self { mesh_id: DM_INVALID_MESH_ID, hit: DmRayHit::ffi_fallback() }
    }
}

pub(crate) fn catch_ffi_panic<T>(label: &str, fallback: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("unexpected kernel panic");
            set_last_error(format!("{label}: kernel panic: {msg}"));
            fallback
        }
    }
}

#[cfg(test)]
mod panic_guard_tests {
    use super::*;

    #[test]
    fn catch_ffi_panic_captures_message_in_last_error_without_aborting() {
        clear_last_error();
        let res = catch_ffi_panic("test_op", -1, || -> i32 {
            panic!("synthetic panic for ffi guard");
        });
        assert_eq!(res, -1);
        let len = dm_last_error_len();
        assert!(len > 0);
        let mut buf = vec![0u8; len as usize + 1];
        let copied = unsafe { dm_last_error_copy(buf.as_mut_ptr(), buf.len() as u32) };
        let msg = std::str::from_utf8(&buf[..copied as usize]).unwrap();
        assert!(msg.contains("test_op: kernel panic: synthetic panic for ffi guard"), "got: {msg}");
    }

    #[cfg(windows)]
    #[test]
    fn native_crash_report_formats_common_windows_exception_codes_without_alloc() {
        let mut buf = [0u8; 512];
        let n_av = win_native_crash::format_report(
            0xC000_0005,
            0,
            0x0000_7FF6_1234_5678,
            2,
            &[1, 0x0000_0000_0000_0010],
            &mut buf,
        );
        let s_av = std::str::from_utf8(&buf[..n_av]).unwrap();
        assert!(s_av.contains("0xC0000005 (STATUS_ACCESS_VIOLATION)"), "got: {s_av}");
        assert!(s_av.contains("access_type: write"), "got: {s_av}");
        assert!(s_av.contains("fault_address: 0x"), "got: {s_av}");

        let n_so = win_native_crash::format_report(0xC000_00FD, 0, 0x1234, 0, &[], &mut buf);
        let s_so = std::str::from_utf8(&buf[..n_so]).unwrap();
        assert!(s_so.contains("0xC00000FD (STATUS_STACK_OVERFLOW)"), "got: {s_so}");

        let n_ff = win_native_crash::format_report(0xC000_0409, 1, 0xABCD, 0, &[], &mut buf);
        let s_ff = std::str::from_utf8(&buf[..n_ff]).unwrap();
        assert!(s_ff.contains("0xC0000409 (STATUS_STACK_BUFFER_OVERRUN)"), "got: {s_ff}");

        // Installing hook + SEH filter via dm_abi_version must succeed cleanly.
        assert_eq!(dm_abi_version(), DM_ABI_VERSION);
    }
}

unsafe fn copy_utf8_to_c(src: &str, out: *mut u8, cap: u32) -> u32 {
    let bytes = src.as_bytes();
    if out.is_null() || cap == 0 {
        return bytes.len() as u32;
    }
    let max_copy = (cap as usize).saturating_sub(1);
    let n = bytes.len().min(max_copy);
    unsafe {
        if n > 0 {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, n);
        }
        *out.add(n) = 0;
    }
    n as u32
}

pub struct DmScene {
    inner: Scene,
    /// Skeletons that `dm_scene_import_project` read and `dm_scene_take_skeleton` has not handed out yet.
    read_skeletons: std::collections::VecDeque<dittomesh_core::Skeleton>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmBrushParams {
    pub kind: u32,
    pub falloff: u32,
    pub radius: f32,
    pub strength: f32,
    pub secondary: f32,
    pub invert: u32,
    pub symmetry: u32,
    pub radial_x: u32,
    pub radial_y: u32,
    pub radial_z: u32,
}

impl From<DmBrushParams> for BrushParams {
    fn from(p: DmBrushParams) -> Self {
        let kind = match p.kind {
            1 => BrushKind::Clay,
            2 => BrushKind::ClayStrips,
            3 => BrushKind::Inflate,
            4 => BrushKind::Smooth,
            5 => BrushKind::Grab,
            6 => BrushKind::Pinch,
            7 => BrushKind::Crease,
            8 => BrushKind::Flatten,
            9 => BrushKind::Scrape,
            10 => BrushKind::Fill,
            11 => BrushKind::Mask,
            12 => BrushKind::WeightPaint,
            13 => BrushKind::Elastic,
            14 => BrushKind::SnakeHook,
            15 => BrushKind::Twist,
            16 => BrushKind::SlideRelax,
            17 => BrushKind::FaceSet,
            18 => BrushKind::DrawSharp,
            19 => BrushKind::Layer,
            20 => BrushKind::Thumb,
            21 => BrushKind::Nudge,
            22 => BrushKind::Blob,
            23 => BrushKind::Pose,
            24 => BrushKind::Boundary,
            25 => BrushKind::Cloth,
            26 => BrushKind::VertexPaint,
            27 => BrushKind::PaintSmear,
            28 => BrushKind::MultiPlaneScrape,
            29 => BrushKind::SceneProject,
            30 => BrushKind::Simplify,
            31 => BrushKind::Remesh,
            _ => BrushKind::Draw,
        };
        let falloff = falloff_from_u32(p.falloff);
        Self {
            kind,
            falloff,
            radius: p.radius,
            strength: p.strength,
            secondary: p.secondary,
            invert: p.invert,
            symmetry: SymmetryFlags(p.symmetry),
            radial_symmetry: [p.radial_x.max(1), p.radial_y.max(1), p.radial_z.max(1)],
        }
    }
}

fn falloff_from_u32(v: u32) -> FalloffCurve {
    match v {
        1 => FalloffCurve::Sphere,
        2 => FalloffCurve::Root,
        3 => FalloffCurve::Sharp,
        4 => FalloffCurve::Linear,
        5 => FalloffCurve::Constant,
        _ => FalloffCurve::Smooth,
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmRayHit {
    pub t: f32,
    pub u: f32,
    pub v: f32,
    pub tri_index: u32,
    pub face_index: u32,
    pub hit: u32,
    pub pos_x: f32,
    pub pos_y: f32,
    pub pos_z: f32,
    pub norm_x: f32,
    pub norm_y: f32,
    pub norm_z: f32,
}

/// The look of an imported material. Channels are linear and multiply the pictures, which are numbers or -1.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmImportedMaterial {
    pub base_color: [f32; 4],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub opaque: u32,
    pub base_picture: i32,
    pub metal_rough_picture: i32,
    pub occlusion_picture: i32,
    pub normal_picture: i32,
    pub emissive_picture: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmCadFaceRef {
    pub body_id: u64,
    pub face_id: u32,
    pub valid: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmRenderView {
    pub px: *const f32,
    pub py: *const f32,
    pub pz: *const f32,
    pub nx: *const f32,
    pub ny: *const f32,
    pub nz: *const f32,
    pub tri_indices: *const u32,
    pub moonshine_vertices: *const MoonshineVertex48,
    pub dirty_ranges: *const DirtyRange,
    pub vertex_count: u32,
    pub tri_count: u32,
    pub dirty_range_count: u32,
    pub _pad: u32,
    pub geometry_generation: u64,
    pub topology_generation: u64,
    pub attribute_generation: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmAttrView {
    pub data: *const u8,
    pub byte_len: usize,
    pub elem_count: u32,
    pub attr_type: u32,
    pub valid: u32,
    pub _pad: u32,
}

fn domain_from_u32(v: u32) -> AttrDomain {
    match v {
        1 => AttrDomain::Edge,
        2 => AttrDomain::Face,
        3 => AttrDomain::Corner,
        4 => AttrDomain::Mesh,
        _ => AttrDomain::Vertex,
    }
}

fn mode_from_u32(v: u32) -> MeshMode {
    match v {
        1 => MeshMode::Edit,
        2 => MeshMode::Sculpt,
        3 => MeshMode::UvEdit,
        4 => MeshMode::Paint,
        5 => MeshMode::WeightPaint,
        _ => MeshMode::Object,
    }
}

#[cfg(windows)]
mod win_native_crash {
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const GENERIC_WRITE: u32 = 0x4000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const CREATE_ALWAYS: u32 = 2;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const INVALID_HANDLE_VALUE: isize = -1;

    #[repr(C)]
    pub struct ExceptionRecord {
        pub exception_code: u32,
        pub exception_flags: u32,
        pub exception_record: *const ExceptionRecord,
        pub exception_address: *const c_void,
        pub number_parameters: u32,
        pub exception_information: [usize; 15],
    }

    #[repr(C)]
    pub struct ExceptionPointers {
        pub exception_record: *const ExceptionRecord,
        pub context_record: *const c_void,
    }

    type UnhandledExceptionFilterFn =
        unsafe extern "system" fn(exception_info: *const ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(
            filter: Option<UnhandledExceptionFilterFn>,
        ) -> Option<UnhandledExceptionFilterFn>;
        fn CreateFileW(
            file_name: *const u16,
            desired_access: u32,
            share_mode: u32,
            security_attributes: *const c_void,
            creation_disposition: u32,
            flags_and_attributes: u32,
            template_file: *const c_void,
        ) -> *mut c_void;
        fn WriteFile(
            file: *mut c_void,
            buffer: *const u8,
            number_of_bytes_to_write: u32,
            number_of_bytes_written: *mut u32,
            overlapped: *mut c_void,
        ) -> i32;
        fn CloseHandle(object: *mut c_void) -> i32;
    }

    static mut CRASH_PATH_W: [u16; 1024] = [0; 1024];
    static CRASH_PATH_READY: AtomicBool = AtomicBool::new(false);
    static IN_CRASH_HANDLER: AtomicBool = AtomicBool::new(false);
    static PREV_FILTER: AtomicUsize = AtomicUsize::new(0);

    struct StackBuf {
        data: [u8; 512],
        len: usize,
    }

    impl StackBuf {
        const fn new() -> Self {
            Self { data: [0; 512], len: 0 }
        }

        fn push_bytes(&mut self, s: &[u8]) {
            let rem = self.data.len().saturating_sub(self.len);
            let n = s.len().min(rem);
            self.data[self.len..self.len + n].copy_from_slice(&s[..n]);
            self.len += n;
        }

        fn push_hex_u32(&mut self, v: u32) {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let mut tmp = [b'0'; 10];
            tmp[0] = b'0';
            tmp[1] = b'x';
            for i in 0..8 {
                let shift = (7 - i) * 4;
                tmp[2 + i] = HEX[((v >> shift) & 0xF) as usize];
            }
            self.push_bytes(&tmp);
        }

        fn push_hex_usize(&mut self, v: usize) {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            let mut tmp = [b'0'; 18];
            tmp[0] = b'0';
            tmp[1] = b'x';
            let digits = std::mem::size_of::<usize>() * 2;
            for i in 0..digits {
                let shift = (digits - 1 - i) * 4;
                tmp[2 + i] = HEX[((v >> shift) & 0xF) as usize];
            }
            self.push_bytes(&tmp[..2 + digits]);
        }
    }

    fn exception_name(code: u32) -> &'static [u8] {
        match code {
            0xC000_0005 => b"STATUS_ACCESS_VIOLATION",
            0xC000_00FD => b"STATUS_STACK_OVERFLOW",
            0xC000_0409 => b"STATUS_STACK_BUFFER_OVERRUN",
            0xC000_001D => b"STATUS_ILLEGAL_INSTRUCTION",
            0xC000_0094 => b"STATUS_INTEGER_DIVIDE_BY_ZERO",
            0xC000_0374 => b"STATUS_HEAP_CORRUPTION",
            0xC000_0006 => b"STATUS_IN_PAGE_ERROR",
            0x8000_0003 => b"STATUS_BREAKPOINT",
            0xE06D_7363 => b"MSVC_CPP_EXCEPTION",
            _ => b"UNKNOWN_NATIVE_EXCEPTION",
        }
    }

    pub(super) fn format_report(
        code: u32,
        flags: u32,
        fault_addr: usize,
        num_params: u32,
        params: &[usize],
        out: &mut [u8; 512],
    ) -> usize {
        let mut buf = StackBuf::new();
        buf.push_bytes(b"=== dittoMESH Native Crash (Windows SEH) ===\nexception_code: ");
        buf.push_hex_u32(code);
        buf.push_bytes(b" (");
        buf.push_bytes(exception_name(code));
        buf.push_bytes(b")\nfault_address: ");
        buf.push_hex_usize(fault_addr);
        buf.push_bytes(b"\nexception_flags: ");
        buf.push_hex_u32(flags);
        buf.push_bytes(b"\n");
        if code == 0xC000_0005 && num_params >= 2 && params.len() >= 2 {
            let op: &[u8] = match params[0] {
                0 => b"read",
                1 => b"write",
                8 => b"execute/DEP",
                _ => b"unknown",
            };
            buf.push_bytes(b"access_type: ");
            buf.push_bytes(op);
            buf.push_bytes(b"\naccess_address: ");
            buf.push_hex_usize(params[1]);
            buf.push_bytes(b"\n");
        }
        out[..buf.len].copy_from_slice(&buf.data[..buf.len]);
        buf.len
    }

    unsafe extern "system" fn unhandled_exception_filter(info: *const ExceptionPointers) -> i32 {
        if !IN_CRASH_HANDLER.swap(true, Ordering::SeqCst) && CRASH_PATH_READY.load(Ordering::Acquire) {
            let mut report = [0u8; 512];
            let len = if !info.is_null() {
                let rec = unsafe { (*info).exception_record };
                if !rec.is_null() {
                    let r = unsafe { &*rec };
                    let np = (r.number_parameters as usize).min(r.exception_information.len());
                    format_report(
                        r.exception_code,
                        r.exception_flags,
                        r.exception_address as usize,
                        r.number_parameters,
                        &r.exception_information[..np],
                        &mut report,
                    )
                } else {
                    format_report(0, 0, 0, 0, &[], &mut report)
                }
            } else {
                format_report(0, 0, 0, 0, &[], &mut report)
            };

            let handle = unsafe {
                CreateFileW(
                    std::ptr::addr_of!(CRASH_PATH_W) as *const u16,
                    GENERIC_WRITE,
                    FILE_SHARE_READ,
                    std::ptr::null(),
                    CREATE_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    std::ptr::null(),
                )
            };
            if !handle.is_null() && handle as isize != INVALID_HANDLE_VALUE {
                let mut written: u32 = 0;
                unsafe {
                    WriteFile(
                        handle,
                        report.as_ptr(),
                        len as u32,
                        &mut written,
                        std::ptr::null_mut(),
                    );
                    CloseHandle(handle);
                }
            }
        }

        let prev_addr = PREV_FILTER.load(Ordering::Acquire);
        if prev_addr != 0 {
            let prev: UnhandledExceptionFilterFn = unsafe { std::mem::transmute(prev_addr) };
            return unsafe { prev(info) };
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    pub fn install() {
        if let Some(home) = std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
        {
            let crash_dir = std::path::PathBuf::from(home)
                .join(".ditto3d")
                .join("crashes")
                .join("ditto3d");
            let _ = std::fs::create_dir_all(&crash_dir);
            let path = crash_dir.join("last-native-crash.txt");
            let wide: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(path.as_os_str())
                .chain(std::iter::once(0))
                .collect();
            if wide.len() <= 1024 {
                unsafe {
                    let dst = std::ptr::addr_of_mut!(CRASH_PATH_W) as *mut u16;
                    std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
                }
                CRASH_PATH_READY.store(true, Ordering::Release);
            }
        }
        let prev = unsafe { SetUnhandledExceptionFilter(Some(unhandled_exception_filter)) };
        if let Some(p) = prev {
            let addr = p as usize;
            if addr != unhandled_exception_filter as *const () as usize {
                PREV_FILTER.store(addr, Ordering::Release);
            }
        }
    }
}

fn install_rust_panic_hook() {
    static HOOK_ONCE: std::sync::Once = std::sync::Once::new();
    HOOK_ONCE.call_once(|| {
        #[cfg(windows)]
        win_native_crash::install();
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let msg = info
                .payload()
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| info.payload().downcast_ref::<String>().map(String::as_str))
                .unwrap_or("<non-string panic payload>");
            let loc = info
                .location()
                .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
                .unwrap_or_else(|| "<unknown location>".to_string());
            let thread_name = std::thread::current()
                .name()
                .unwrap_or("unnamed")
                .to_string();
            let epoch = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let bt = std::backtrace::Backtrace::force_capture();
            let report = format!(
                "=== dittoMESH Rust panic (epoch={epoch}, thread={thread_name}) ===\nlocation: {loc}\nmessage: {msg}\nbacktrace:\n{bt}\n\n"
            );
            eprintln!("{report}");
            // A program that listens keeps its own report, so nothing more is written here.
            if failure::tell(failure::Failure::Panic, &format!("{msg}\n  at {loc}, on thread {thread_name}\n{bt}")) {
                return;
            }
            if let Some(home) = std::env::var_os("USERPROFILE")
                .filter(|v| !v.is_empty())
                .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
            {
                let base = std::path::PathBuf::from(home).join(".ditto3d");
                let crash_dir = base.join("crashes").join("ditto3d");
                let _ = std::fs::create_dir_all(&crash_dir);
                let _ = std::fs::write(crash_dir.join("last-rust-panic.txt"), &report);
                let log_dir = base.join("ditto3d").join("logs");
                let _ = std::fs::create_dir_all(&log_dir);
                if let Ok(mut f) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(log_dir.join("crash.log"))
                {
                    use std::io::Write;
                    let _ = f.write_all(report.as_bytes());
                    let _ = f.flush();
                }
            }
            prev(info);
        }));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_abi_version() -> u32 {
    catch_ffi_panic("dm_abi_version", FfiFallback::ffi_fallback(), || {
    install_rust_panic_hook();
    DM_ABI_VERSION
})
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_zig_version() -> u32 {
    catch_ffi_panic("dm_zig_version", FfiFallback::ffi_fallback(), || {
    zig_abi_version()
})
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_scene_create() -> *mut DmScene {
    catch_ffi_panic("dm_scene_create", FfiFallback::ffi_fallback(), || {
    install_rust_panic_hook();
    Box::into_raw(Box::new(DmScene { inner: Scene::new(), read_skeletons: Default::default() }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_destroy(scene: *mut DmScene) {
    catch_ffi_panic("dm_scene_destroy", FfiFallback::ffi_fallback(), || {
    if !scene.is_null() {
        unsafe { drop(Box::from_raw(scene)) };
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_mesh_count(scene: *const DmScene) -> u32 {
    catch_ffi_panic("dm_scene_mesh_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    unsafe { (*scene).inner.mesh_count() as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_remove_mesh(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_scene_remove_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    i32::from(unsafe { (*scene).inner.remove_mesh(mesh_id).is_some() })
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_enforce_selection_invariant(
    scene: *mut DmScene,
    allowed_ids: *const u64,
    allowed_count: u32,
    allowed_domain: i32,
) -> u32 {
    catch_ffi_panic("dm_scene_enforce_selection_invariant", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let ids: &[u64] = if allowed_ids.is_null() || allowed_count == 0 {
            &[]
        } else {
            unsafe { slice::from_raw_parts(allowed_ids, allowed_count as usize) }
        };
        let dom = match allowed_domain {
            0 => Some(dittomesh_core::SelectionDomain::Vertex),
            1 => Some(dittomesh_core::SelectionDomain::Edge),
            2 => Some(dittomesh_core::SelectionDomain::Face),
            _ => None,
        };
        unsafe { (*scene).inner.enforce_selection_invariant(ids, dom) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_cube(scene: *mut DmScene, size: f32) -> u64 {
    catch_ffi_panic("dm_mesh_create_cube", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_cube(size)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_grid(
    scene: *mut DmScene,
    width: f32,
    depth: f32,
    cols: u32,
    rows: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_grid", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_grid(width, depth, cols, rows)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_sculpt_grid(
    scene: *mut DmScene,
    width: f32,
    depth: f32,
    cols: u32,
    rows: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_sculpt_grid", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_sculpt_grid(width, depth, cols, rows)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_icosphere(
    scene: *mut DmScene,
    radius: f32,
    subdivisions: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_icosphere", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_icosphere(radius, subdivisions)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_quad_sphere(
    scene: *mut DmScene,
    radius: f32,
    subdivisions: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_quad_sphere", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe { (*scene).inner.add_mesh(primitives::make_quad_sphere(radius, subdivisions)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_torus(
    scene: *mut DmScene,
    major_radius: f32,
    minor_radius: f32,
    major_segs: u32,
    minor_segs: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_torus", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DM_INVALID_MESH_ID;
    }
    unsafe {
        (*scene)
            .inner
            .add_mesh(primitives::make_torus(major_radius, minor_radius, major_segs, minor_segs))
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_from_triangles(
    scene: *mut DmScene,
    positions_xyz: *const f32,
    vert_count: u32,
    tri_indices: *const u32,
    tri_count: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_from_triangles", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || positions_xyz.is_null() || tri_indices.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let pos = unsafe { slice::from_raw_parts(positions_xyz, vert_count as usize * 3) };
    let idx = unsafe { slice::from_raw_parts(tri_indices, tri_count as usize * 3) };
    unsafe { (*scene).inner.add_mesh(Mesh::from_triangles("Imported", pos, idx)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_import_obj(
    scene: *mut DmScene,
    obj_utf8: *const u8,
    byte_len: usize,
) -> u64 {
    catch_ffi_panic("dm_mesh_import_obj", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || obj_utf8.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let bytes = unsafe { slice::from_raw_parts(obj_utf8, byte_len) };
    // Names and comments can be in any encoding, and none of them change the shape.
    let mesh = match io::import_obj("ObjMesh", &String::from_utf8_lossy(bytes)) {
        Ok(m) => { clear_last_error(); m }
        Err(e) => { set_last_error(format!("OBJ import failed: {e}")); return DM_INVALID_MESH_ID; }
    };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_import_stl(
    scene: *mut DmScene,
    stl_bytes: *const u8,
    byte_len: usize,
) -> u64 {
    catch_ffi_panic("dm_mesh_import_stl", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || stl_bytes.is_null() || byte_len == 0 {
        return DM_INVALID_MESH_ID;
    }
    let bytes = unsafe { slice::from_raw_parts(stl_bytes, byte_len) };
    let Some(mesh) = io::import_stl_auto("StlMesh", bytes) else {
        return DM_INVALID_MESH_ID;
    };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_export_stl(
    scene: *const DmScene,
    mesh_id: u64,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mesh_export_stl", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_len.is_null() {
        return std::ptr::null_mut();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        unsafe { *out_len = 0 };
        return std::ptr::null_mut();
    };
    let bytes = io::export_stl_binary(&exported(mesh).geom);
    let len = bytes.len();
    let boxed = bytes.into_boxed_slice();
    unsafe { *out_len = len };
    Box::into_raw(boxed) as *mut u8
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_mode(scene: *mut DmScene, mesh_id: u64, mode: u32) -> i32 {
    catch_ffi_panic("dm_mesh_set_mode", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.set_mode(mode_from_u32(mode));
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_sync_render_view(
    scene: *mut DmScene,
    mesh_id: u64,
    out_view: *mut DmRenderView,
) -> i32 {
    catch_ffi_panic("dm_mesh_sync_render_view", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_view.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.sync_moonshine_render_buffer();
    let ranges = mesh.dirty.gpu_dirty_ranges();
    unsafe {
        *out_view = DmRenderView {
            px: mesh.geom.px.as_ptr(),
            py: mesh.geom.py.as_ptr(),
            pz: mesh.geom.pz.as_ptr(),
            nx: mesh.geom.nx.as_ptr(),
            ny: mesh.geom.ny.as_ptr(),
            nz: mesh.geom.nz.as_ptr(),
            tri_indices: mesh.geom.tri_indices.as_ptr(),
            moonshine_vertices: mesh.geom.moonshine_vertices.as_ptr(),
            dirty_ranges: ranges.as_ptr(),
            vertex_count: mesh.geom.vertex_count() as u32,
            tri_count: mesh.geom.tri_count() as u32,
            dirty_range_count: ranges.len() as u32,
            _pad: 0,
            geometry_generation: mesh.dirty.geometry_generation,
            topology_generation: mesh.dirty.topology_generation,
            attribute_generation: mesh.dirty.attribute_generation,
        };
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_clear_gpu_dirty_ranges(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_clear_gpu_dirty_ranges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.clear_gpu_dirty_ranges();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_attr_view(
    scene: *const DmScene,
    mesh_id: u64,
    domain: u32,
    name_utf8: *const u8,
    name_len: usize,
    out_view: *mut DmAttrView,
) -> i32 {
    catch_ffi_panic("dm_mesh_get_attr_view", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || name_utf8.is_null() || out_view.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return 0;
    };
    let name_bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
    let Ok(name) = std::str::from_utf8(name_bytes) else {
        return 0;
    };
    if let Some(col) = mesh.attrs.get(domain_from_u32(domain), name) {
        let (ptr, byte_len) = col.as_raw_bytes();
        unsafe {
            *out_view = DmAttrView {
                data: ptr,
                byte_len,
                elem_count: col.len() as u32,
                attr_type: col.attr_type() as u32,
                valid: 1,
                _pad: 0,
            };
        }
        1
    } else {
        unsafe {
            *out_view = DmAttrView {
                data: std::ptr::null(),
                byte_len: 0,
                elem_count: 0,
                attr_type: 0,
                valid: 0,
                _pad: 0,
            };
        }
        0
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_raycast(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max: f32,
) -> DmRayHit {
    catch_ffi_panic("dm_mesh_raycast", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() };
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() };
    };
    ray_hit(mesh.raycast([ox, oy, oz], [dx, dy, dz], t_max))
})
}

fn ray_hit(hit: Option<dittomesh_core::RayHit>) -> DmRayHit {
    match hit {
        Some(h) => DmRayHit {
            t: h.t,
            u: h.u,
            v: h.v,
            tri_index: h.tri_index,
            face_index: h.face_index,
            hit: 1,
            pos_x: h.position[0],
            pos_y: h.position[1],
            pos_z: h.position[2],
            norm_x: h.normal[0],
            norm_y: h.normal[1],
            norm_z: h.normal[2],
        },
        None => DmRayHit { tri_index: DM_NO_HIT, face_index: DM_NO_HIT, ..Default::default() },
    }
}

/// The brushes that change the detail take it in world units, like the radius: gives it the scale of the mesh.
fn detail_in_local(params: &mut BrushParams, local_radius: f32) {
    if matches!(params.kind, BrushKind::Simplify | BrushKind::Remesh) && params.radius > 1e-8 {
        params.secondary *= local_radius / params.radius;
    }
}

fn world_to_local_sculpt(mesh: &Mesh, pos: [f32; 3], norm: [f32; 3], radius: f32) -> ([f32; 3], [f32; 3], f32) {
    if mesh.transform == Mesh::IDENTITY_MAT4 {
        return (pos, norm, radius);
    }
    let Some(inv) = dittomesh_core::invert_mat4(&mesh.transform) else {
        return (pos, norm, radius);
    };
    let lp = [
        inv[0] * pos[0] + inv[4] * pos[1] + inv[8] * pos[2] + inv[12],
        inv[1] * pos[0] + inv[5] * pos[1] + inv[9] * pos[2] + inv[13],
        inv[2] * pos[0] + inv[6] * pos[1] + inv[10] * pos[2] + inv[14],
    ];
    let rx = inv[0] * norm[0] + inv[4] * norm[1] + inv[8] * norm[2];
    let ry = inv[1] * norm[0] + inv[5] * norm[1] + inv[9] * norm[2];
    let rz = inv[2] * norm[0] + inv[6] * norm[1] + inv[10] * norm[2];
    let nl = (rx * rx + ry * ry + rz * rz).sqrt();
    let ln = if nl > 1e-12 { [rx / nl, ry / nl, rz / nl] } else { norm };
    // Average linear scale of inverse transform for brush radius conversion.
    let sx = (inv[0] * inv[0] + inv[1] * inv[1] + inv[2] * inv[2]).sqrt();
    let sy = (inv[4] * inv[4] + inv[5] * inv[5] + inv[6] * inv[6]).sqrt();
    let sz = (inv[8] * inv[8] + inv[9] * inv[9] + inv[10] * inv[10]).sqrt();
    let avg_s = (sx + sy + sz) * (1.0 / 3.0);
    (lp, ln, radius * avg_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_begin_stroke(
    scene: *mut DmScene,
    mesh_id: u64,
    brush_kind: u32,
    cx: f32,
    cy: f32,
    cz: f32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_begin_stroke", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let params = BrushParams::from(DmBrushParams { kind: brush_kind, ..Default::default() });
    let (lp, _, _) = world_to_local_sculpt(mesh, [cx, cy, cz], [0.0, 1.0, 0.0], 1.0);
    mesh.begin_sculpt_stroke(params.kind, lp);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_set_symmetry_origin(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_set_symmetry_origin", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let (lo, _, _) = world_to_local_sculpt(mesh, [ox, oy, oz], [0.0, 1.0, 0.0], 1.0);
    mesh.stroke.sym_origin = lo;
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_set_falloff_hardness(
    scene: *mut DmScene,
    mesh_id: u64,
    hardness: f32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_set_falloff_hardness", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.stroke.falloff_hardness = hardness.clamp(0.0, 1.0);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_dab(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32,
    cy: f32,
    cz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    params: *const DmBrushParams,
) -> DabResult {
    if scene.is_null() || params.is_null() {
        return DabResult::default();
    }
    catch_ffi_panic("dm_sculpt_dab", DabResult::default(), || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return DabResult::default();
        };
        let mut p = BrushParams::from(unsafe { *params });
        let (lp, ln, lr) = world_to_local_sculpt(mesh, [cx, cy, cz], [nx, ny, nz], p.radius);
        detail_in_local(&mut p, lr);
        p.radius = lr;
        mesh.sculpt_dab(lp, ln, p)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_stroke_to(
    scene: *mut DmScene,
    mesh_id: u64,
    tx: f32,
    ty: f32,
    tz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    params: *const DmBrushParams,
    spacing_ratio: f32,
) -> DabResult {
    if scene.is_null() || params.is_null() {
        return DabResult::default();
    }
    catch_ffi_panic("dm_sculpt_stroke_to", DabResult::default(), || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return DabResult::default();
        };
        let mut p = BrushParams::from(unsafe { *params });
        let (lp, ln, lr) = world_to_local_sculpt(mesh, [tx, ty, tz], [nx, ny, nz], p.radius);
        detail_in_local(&mut p, lr);
        p.radius = lr;
        mesh.sculpt_stroke_to(lp, ln, p, spacing_ratio)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_end_stroke(scene: *mut DmScene, mesh_id: u64) -> i32 {
    if scene.is_null() {
        return 0;
    }
    catch_ffi_panic("dm_sculpt_end_stroke", 0, || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        mesh.end_sculpt_stroke();
        1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_set_alpha_stencil(
    scene: *mut DmScene,
    mesh_id: u64,
    alpha: *const f32,
    width: u32,
    height: u32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_set_alpha_stencil", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    if alpha.is_null() || width < 2 || height < 2 {
        mesh.set_brush_alpha(None);
    } else {
        let data = unsafe { slice::from_raw_parts(alpha, (width as usize) * (height as usize)) }.to_vec();
        mesh.set_brush_alpha(Some(BrushAlpha { width, height, data }));
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_clear(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_mask_clear", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_clear();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_invert(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_mask_invert", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_invert();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_smooth(scene: *mut DmScene, mesh_id: u64, iterations: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_mask_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_smooth(iterations);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_grow_shrink(
    scene: *mut DmScene,
    mesh_id: u64,
    grow: u32,
    iterations: u32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_mask_grow_shrink", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if grow != 0 {
        mesh.mask_grow(iterations.max(1));
    } else {
        mesh.mask_shrink(iterations.max(1));
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_set_mask_enabled(scene: *mut DmScene, mesh_id: u64, enabled: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_set_mask_enabled", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.set_mask_enabled(enabled != 0);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_get_mask_enabled(scene: *const DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_get_mask_enabled", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 1; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 1; };
    if mesh.is_mask_enabled() { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_set_auto_mask(scene: *mut DmScene, mesh_id: u64, flags: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_set_auto_mask", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.set_auto_mask_flags(AutoMaskFlags(flags));
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_get_auto_mask(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_sculpt_get_auto_mask", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.auto_mask_flags().0
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mesh_filter(
    scene: *mut DmScene,
    mesh_id: u64,
    filter_kind: u32,
    strength: f32,
    iterations: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_mesh_filter", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let kind = match filter_kind {
        1 => MeshFilterKind::Smooth,
        2 => MeshFilterKind::SurfaceSmooth,
        3 => MeshFilterKind::Sharpen,
        4 => MeshFilterKind::Sphere,
        5 => MeshFilterKind::Random,
        6 => MeshFilterKind::RelaxFaceSets,
        _ => MeshFilterKind::Inflate,
    };
    mesh.apply_mesh_filter(kind, strength, iterations)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_cloth_step(
    scene: *mut DmScene,
    mesh_id: u64,
    force_kind: u32,
    cx: f32, cy: f32, cz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    substeps: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_cloth_step", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let fk = match force_kind {
        1 => ClothForceKind::Inflate,
        2 => ClothForceKind::Expand,
        3 => ClothForceKind::Pinch,
        _ => ClothForceKind::Gravity,
    };
    mesh.cloth_sim_step(fk, [cx, cy, cz], [dx, dy, dz], radius, strength, substeps)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_color_filter(
    scene: *mut DmScene,
    mesh_id: u64,
    filter_kind: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    strength: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_color_filter", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let ck = match filter_kind {
        1 => ColorFilterKind::Brightness,
        2 => ColorFilterKind::Contrast,
        3 => ColorFilterKind::Saturation,
        4 => ColorFilterKind::Smooth,
        _ => ColorFilterKind::Fill,
    };
    mesh.apply_color_filter(ck, [r, g, b, a], strength)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_box_mask(
    scene: *mut DmScene,
    mesh_id: u64,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
    value: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_box_mask", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.box_mask([min_x, min_y, min_z], [max_x, max_y, max_z], value)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_line_project(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32, oy: f32, oz: f32,
    nx: f32, ny: f32, nz: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_line_project", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.line_project([ox, oy, oz], [nx, ny, nz])
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_extract(
    scene: *mut DmScene,
    mesh_id: u64,
    threshold: f32,
    thickness: f32,
) -> u64 {
    catch_ffi_panic("dm_sculpt_mask_extract", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    let extracted = {
        let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return DM_INVALID_MESH_ID; };
        mesh.mask_extract(threshold, thickness)
    };
    match extracted {
        Some(m) => unsafe { (*scene).inner.add_mesh(m) },
        None => DM_INVALID_MESH_ID,
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_slice(
    scene: *mut DmScene,
    mesh_id: u64,
    threshold: f32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_mask_slice", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.mask_slice(threshold)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_voxel_remesh(
    scene: *mut DmScene,
    mesh_id: u64,
    voxel_size: f32,
    smooth_iterations: u32,
) -> EditResult {
    if scene.is_null() { return EditResult::default(); }
    catch_ffi_panic("dm_mesh_voxel_remesh", EditResult::default(), || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
        mesh.voxel_remesh(voxel_size, smooth_iterations)
    })
}

/// What `dm_mesh_dynamesh` did.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmDynaMeshReport {
    /// 0 remeshed, 1 cancelled, 2 over the quad budget, 3 nothing to remesh, 4 a bad argument, 5
    /// the painted layers cannot move to a new UV layout (UDIM tiles). The mesh and the layers are
    /// untouched unless this is 0.
    pub status: u32,
    pub result: EditResult,
    pub voxel_size: f32,
    /// When over the budget: the quads the size asked for, and an edge length that fits.
    pub quads_needed: u64,
    pub edge_length_that_fits: f32,
    /// Rows of the lattice where the mesh had a hole.
    pub leaking_rows: u32,
    /// 1 when the mesh was inside out as a whole and was read the other way.
    pub was_inside_out: u32,
    /// 1 when the painted layers were moved to a new UV layout. Then the layers have one more step
    /// of history, to be undone together with the remesh.
    pub paint_transferred: u32,
    pub paint_charts: u32,
    /// Texels copied as they were, worked out from their neighbours, and left unpainted because
    /// the old mesh had no surface there.
    pub texels_copied: u64,
    pub texels_resampled: u64,
    pub texels_new: u64,
    /// Texels per unit of length in the new layout, and in the old one if it was made here (else 0).
    pub texel_scale: f32,
    pub texel_scale_before: f32,
    pub remesh_ms: f32,
    pub paint_ms: f32,
}

fn dynamesh_report(done: Result<dittomesh_core::DynaMeshReport, dittomesh_core::DynaMeshError>) -> DmDynaMeshReport {
    use dittomesh_core::DynaMeshError;
    match done {
        Ok(r) => DmDynaMeshReport {
            status: 0,
            result: r.result,
            voxel_size: r.voxel_size,
            leaking_rows: r.leaking_rows,
            was_inside_out: u32::from(r.was_inside_out),
            paint_transferred: u32::from(r.paint.transferred),
            paint_charts: r.paint.charts,
            texels_copied: r.paint.texels_copied,
            texels_resampled: r.paint.texels_resampled,
            texels_new: r.paint.texels_new,
            texel_scale: r.paint.texel_scale,
            texel_scale_before: r.paint.texel_scale_before,
            remesh_ms: r.stage_ms.iter().sum(),
            paint_ms: r.paint.ms,
            ..Default::default()
        },
        Err(DynaMeshError::Cancelled) => DmDynaMeshReport { status: 1, ..Default::default() },
        Err(DynaMeshError::OverBudget { quads_needed, edge_length_that_fits }) => {
            DmDynaMeshReport { status: 2, quads_needed, edge_length_that_fits, ..Default::default() }
        }
        Err(DynaMeshError::EmptyOrNonFinite) => DmDynaMeshReport { status: 3, ..Default::default() },
        Err(DynaMeshError::PaintCannotFollow) => DmDynaMeshReport { status: 5, ..Default::default() },
    }
}

impl DmMaterialStack {
    /// Drops everything worked out from the layers, after they moved to another UV layout.
    fn forget_views(&mut self) {
        self.preview = None;
        self.channel_views.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
        self.cached_brush_stamp = None;
    }
}

/// The layers of these stacks with the material that each belongs to.
fn layers_of<'a>(stacks: &'a mut [&mut DmMaterialStack]) -> Vec<dittomesh_core::SlotPaint<'a>> {
    stacks.iter_mut().map(|stack| dittomesh_core::SlotPaint { slot: stack.slot, stack: &mut stack.inner }).collect()
}

/// Rebuilds the mesh as even quads (DynaMesh). `edge_length` is the size of the quads; when it is
/// not above zero, `resolution` quads span the longest side of the mesh. `project` from 0 to 1
/// pulls the new vertices onto the old surface (1 keeps the volume over repeated remeshes).
/// `max_quads` of 0 means the kernel's own budget. With `stack`, the mesh gets a new UV layout
/// and the painted layers of the stack move to it; without, the UVs are cleared, and the remesh
/// engine chosen for the process does the work. One undo step
/// of the mesh. Returns 1 when the mesh was remeshed; `out_report`, if given, says what happened.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_dynamesh(
    scene: *mut DmScene,
    mesh_id: u64,
    edge_length: f32,
    resolution: u32,
    project: f32,
    smooth_iterations: u32,
    max_quads: u32,
    stack: *mut DmMaterialStack,
    out_report: *mut DmDynaMeshReport,
) -> i32 {
    unsafe { dm_mesh_dynamesh_with_stacks(scene, mesh_id, edge_length, resolution, project, smooth_iterations, max_quads, &raw const stack, 1, out_report) }
}

/// `dm_mesh_dynamesh` for a mesh with several stacks, each with the material that it belongs to: all move to the same new UV
/// layout. Their sizes have to be whole multiples of the smallest one.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_dynamesh_with_stacks(
    scene: *mut DmScene,
    mesh_id: u64,
    edge_length: f32,
    resolution: u32,
    project: f32,
    smooth_iterations: u32,
    max_quads: u32,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    out_report: *mut DmDynaMeshReport,
) -> i32 {
    let mut report = DmDynaMeshReport { status: 4, ..Default::default() };
    if !scene.is_null() {
        report = catch_ffi_panic("dm_mesh_dynamesh", report, || {
            let mut stacks = unsafe { stacks_in(stacks, stack_count) };
            use dittomesh_core::{DynaMeshParams, DynaSize};
            let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return report };
            let mut params = DynaMeshParams {
                size: if edge_length > 0.0 { DynaSize::EdgeLength(edge_length) } else { DynaSize::Resolution(resolution.max(1)) },
                project: if project.is_finite() { project.clamp(0.0, 1.0) } else { 1.0 },
                smooth_iterations: smooth_iterations.min(64),
                ..Default::default()
            };
            if max_quads > 0 {
                params.max_quads = max_quads;
            }
            // The switch back to the old remesh holds here too. That one knows nothing of paint.
            if stacks.is_empty() && dittomesh_core::remesh_engine() == dittomesh_core::RemeshEngine::Legacy && edge_length > 0.0 {
                let result = mesh.voxel_remesh(edge_length, params.smooth_iterations);
                return DmDynaMeshReport { status: 0, result, voxel_size: edge_length, ..Default::default() };
            }
            let done = mesh.dynamesh_with_stacks(&params, None, &mut layers_of(&mut stacks));
            if done.as_ref().is_ok_and(|r| r.paint.transferred) {
                stacks.iter_mut().for_each(|stack| stack.forget_views());
            }
            dynamesh_report(done)
        });
    }
    if !out_report.is_null() {
        unsafe { *out_report = report };
    }
    i32::from(report.status == 0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_dyntopo_refine(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    detail_size: f32,
) -> u32 {
    if scene.is_null() { return 0; }
    catch_ffi_panic("dm_mesh_dyntopo_refine", 0, || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
        let (lp, _, lr) = world_to_local_sculpt(mesh, [cx, cy, cz], [0.0, 1.0, 0.0], radius);
        let scale_ratio = if radius > 1e-8 { lr / radius } else { 1.0 };
        mesh.dyntopo_raise_in_sphere(lp, lr, detail_size * scale_ratio)
    })
}

/// Chooses the refine that dynamic topology steps run from now on: 0 is the thorough one, which
/// examines every triangle under the brush, 1 the focused one. Returns 1, or 0 for another value.
#[unsafe(no_mangle)]
pub extern "C" fn dm_set_dyntopo_refine(refine: u32) -> i32 {
    use dittomesh_core::remesh::{DyntopoRefine, set_dyntopo_refine};
    match refine {
        0 => set_dyntopo_refine(DyntopoRefine::Thorough),
        1 => set_dyntopo_refine(DyntopoRefine::Focused),
        _ => return 0,
    }
    1
}

/// The refine that dynamic topology steps run: 0 thorough, 1 focused.
#[unsafe(no_mangle)]
pub extern "C" fn dm_dyntopo_refine() -> u32 {
    dittomesh_core::remesh::dyntopo_refine() as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_decimate_qem(
    scene: *mut DmScene,
    mesh_id: u64,
    target_ratio: f32,
    preserve_boundaries: u32,
) -> EditResult {
    if scene.is_null() { return EditResult::default(); }
    catch_ffi_panic("dm_mesh_decimate_qem", EditResult::default(), || {
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
        mesh.decimate_qem(target_ratio, preserve_boundaries != 0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_add_level(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_multires_add_level", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.multires_add_level()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_switch_level(
    scene: *mut DmScene,
    mesh_id: u64,
    target_level: u32,
) -> i32 {
    catch_ffi_panic("dm_multires_switch_level", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.multires_switch_level(target_level))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_level_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_multires_level_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.multires_level_count()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_active_level(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_multires_active_level", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    if mesh.multires_level_count() > 0 { mesh.multires.active_level } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_clear_selection(scene: *mut DmScene, mesh_id: u64, domain: u32) -> i32 {
    catch_ffi_panic("dm_edit_clear_selection", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    match domain_from_u32(domain) {
        AttrDomain::Vertex => mesh.attrs.vert_select.clear_all(),
        AttrDomain::Edge => mesh.attrs.edge_select.clear_all(),
        AttrDomain::Face => mesh.attrs.face_select.clear_all(),
        _ => {}
    }
    mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_all(scene: *mut DmScene, mesh_id: u64, domain: u32) -> i32 {
    catch_ffi_panic("dm_edit_select_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.ensure_topology();
    mesh.fit_attributes();
    match domain_from_u32(domain) {
        AttrDomain::Vertex => mesh.attrs.vert_select.set_all(),
        AttrDomain::Edge => mesh.attrs.edge_select.set_all(),
        AttrDomain::Face => mesh.attrs.face_select.set_all(),
        _ => {}
    }
    mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_set_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    domain: u32,
    index: u32,
    selected: u32,
) -> i32 {
    catch_ffi_panic("dm_edit_set_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.ensure_topology();
    mesh.fit_attributes();
    let idx = index as usize;
    let val = selected != 0;
    match domain_from_u32(domain) {
        AttrDomain::Vertex if idx < mesh.attrs.vert_select.len() => mesh.attrs.vert_select.set(idx, val),
        AttrDomain::Edge if idx < mesh.attrs.edge_select.len() => mesh.attrs.edge_select.set(idx, val),
        AttrDomain::Face if idx < mesh.attrs.face_select.len() => mesh.attrs.face_select.set(idx, val),
        _ => return 0,
    }
    mesh.dirty.attribute_generation = mesh.dirty.attribute_generation.wrapping_add(1);
    1
})
}

/// Returns zero-copy pointer to `mesh.geom.tri_to_face` (`u32` face index per triangle) and writes its length to `out_count`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_tri_to_face(
    scene: *const DmScene,
    mesh_id: u64,
    out_count: *mut u32,
) -> *const u32 {
    catch_ffi_panic("dm_mesh_tri_to_face", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        if !out_count.is_null() {
            unsafe { *out_count = 0; }
        }
        return std::ptr::null();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        if !out_count.is_null() {
            unsafe { *out_count = 0; }
        }
        return std::ptr::null();
    };
    let len = mesh.geom.tri_to_face.len();
    if !out_count.is_null() {
        unsafe { *out_count = len as u32; }
    }
    if len == 0 { std::ptr::null() } else { mesh.geom.tri_to_face.as_ptr() }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_subdivide_catmull_clark(
    scene: *mut DmScene,
    mesh_id: u64,
    levels: u32,
) -> EditResult {
    catch_ffi_panic("dm_edit_subdivide_catmull_clark", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.subdivide_catmull_clark(levels)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_subdivide_simple(
    scene: *mut DmScene,
    mesh_id: u64,
    levels: u32,
) -> EditResult {
    catch_ffi_panic("dm_edit_subdivide_simple", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.subdivide_simple(levels)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_extrude_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dist_along_normal: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_extrude_selected_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.extrude_selected_faces([ox, oy, oz], dist_along_normal)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_inset_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    thickness: f32,
    depth: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_inset_selected_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.inset_selected_faces(thickness, depth)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bevel_selected_edges(
    scene: *mut DmScene,
    mesh_id: u64,
    width: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_bevel_selected_edges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.bevel_selected_edges(width)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_loop_cut(
    scene: *mut DmScene,
    mesh_id: u64,
    start_edge: u32,
    factor: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_loop_cut", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.loop_cut(start_edge, factor)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_delete_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
) -> EditResult {
    catch_ffi_panic("dm_edit_delete_selected_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.delete_selected_faces()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_merge_vertices_by_distance(
    scene: *mut DmScene,
    mesh_id: u64,
    threshold: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_merge_vertices_by_distance", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.merge_vertices_by_distance(threshold)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_translate_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    dx: f32,
    dy: f32,
    dz: f32,
) -> u32 {
    catch_ffi_panic("dm_edit_translate_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.translate_selected([dx, dy, dz])
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_transform_mat4(
    scene: *mut DmScene,
    mesh_id: u64,
    mat4_col_major: *const f32,
) -> u32 {
    catch_ffi_panic("dm_edit_transform_mat4", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || mat4_col_major.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut m = [0.0f32; 16];
    m.copy_from_slice(unsafe { slice::from_raw_parts(mat4_col_major, 16) });
    mesh.transform_selected_mat4(&m)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_proportional_translate(
    scene: *mut DmScene,
    mesh_id: u64,
    dx: f32,
    dy: f32,
    dz: f32,
    radius: f32,
    falloff: u32,
    connected_only: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_proportional_translate", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.proportional_translate([dx, dy, dz], radius, falloff_from_u32(falloff), connected_only != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bisect_plane(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32, oy: f32, oz: f32,
    nx: f32, ny: f32, nz: f32,
    clear_inner: u32,
    clear_outer: u32,
    fill_cap: u32,
) -> EditResult {
    catch_ffi_panic("dm_edit_bisect_plane", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.bisect_plane([ox, oy, oz], [nx, ny, nz], clear_inner != 0, clear_outer != 0, fill_cap != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_solidify(
    scene: *mut DmScene,
    mesh_id: u64,
    thickness: f32,
    offset: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_solidify", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.solidify(thickness, offset)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_mirror(
    scene: *mut DmScene,
    mesh_id: u64,
    axis: u32,
    bisect_first: u32,
    weld_threshold: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_mirror", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.mirror_mesh(axis, bisect_first != 0, weld_threshold)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_tris_to_quads(
    scene: *mut DmScene,
    mesh_id: u64,
    max_angle_rad: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_tris_to_quads", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.tris_to_quads(max_angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_poke_selected_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    offset: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_poke_selected_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.poke_selected_faces(offset)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_flip_normals(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_flip_normals", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.flip_normals()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_recalculate_normals_outside(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_recalculate_normals_outside", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.recalculate_normals_outside()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_more(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_edit_select_more", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_more_vertices()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_less(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_edit_select_less", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_less_vertices()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_boundary_edges(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_edit_select_boundary_edges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_boundary_edges()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_shortest_path(
    scene: *mut DmScene,
    mesh_id: u64,
    start_vert: u32,
    end_vert: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_select_shortest_path", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_shortest_path(start_vert, end_vert).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_coplanar_faces(
    scene: *mut DmScene,
    mesh_id: u64,
    seed_face: u32,
    max_angle_rad: f32,
) -> u32 {
    catch_ffi_panic("dm_edit_select_coplanar_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_coplanar_faces(seed_face, max_angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_mark_sharp_by_angle(
    scene: *mut DmScene,
    mesh_id: u64,
    angle_rad: f32,
) -> u32 {
    catch_ffi_panic("dm_edit_mark_sharp_by_angle", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mark_sharp_by_angle(angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bevel_edges_profile(
    scene: *mut DmScene,
    mesh_id: u64,
    width: f32,
    segments: u32,
    profile: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_bevel_edges_profile", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.bevel_edges_profile(width, segments, profile)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bevel_selected_vertices(
    scene: *mut DmScene,
    mesh_id: u64,
    width: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_bevel_selected_vertices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.bevel_selected_vertices(width)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_dissolve_selected_edges(
    scene: *mut DmScene,
    mesh_id: u64,
) -> EditResult {
    catch_ffi_panic("dm_edit_dissolve_selected_edges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.dissolve_selected_edges()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_limited_dissolve(
    scene: *mut DmScene,
    mesh_id: u64,
    max_angle_rad: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_limited_dissolve", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.limited_dissolve(max_angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_fill_holes(
    scene: *mut DmScene,
    mesh_id: u64,
    max_sides: u32,
) -> EditResult {
    catch_ffi_panic("dm_edit_fill_holes", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.fill_holes(max_sides)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_shrink_fatten(
    scene: *mut DmScene,
    mesh_id: u64,
    distance: f32,
) -> u32 {
    catch_ffi_panic("dm_edit_shrink_fatten", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.shrink_fatten(distance)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_edge_ring(
    scene: *mut DmScene,
    mesh_id: u64,
    start_edge: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_select_edge_ring", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_edge_ring(start_edge)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_select_faces_by_sides(
    scene: *mut DmScene,
    mesh_id: u64,
    min_sides: u32,
    max_sides: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_select_faces_by_sides", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_faces_by_sides(min_sides, max_sides)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_checker_deselect_vertices(
    scene: *mut DmScene,
    mesh_id: u64,
    nth: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_checker_deselect_vertices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.checker_deselect_vertices(nth)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_undo(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_undo", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    i32::from(mesh.undo())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_redo(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_redo", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    i32::from(mesh.redo())
})
}

/// Starts an edit that ends with [`dm_mesh_end_edit`] and is one step of the history of the mesh.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_begin_edit(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_begin_edit", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        mesh.begin_edit();
        1
    })
}

/// Ends an edit. Returns `1` if it left a step to undo, `0` if it changed nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_end_edit(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_end_edit", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        let changed = mesh.end_edit();
        // Everything in the browser shares a memory of 4 GB.
        #[cfg(target_pointer_width = "32")]
        if changed {
            unsafe { (*scene).inner.limit_history(1 << 30) };
        }
        i32::from(changed)
    })
}

/// How many steps of history lie behind the mesh, counting those given up for memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_history_position(scene: *mut DmScene, mesh_id: u64) -> u64 {
    catch_ffi_panic("dm_mesh_history_position", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        mesh.undo.position()
    })
}

/// Undoes or redoes up to a position. Returns `0`, with nothing changed, if the history no longer reaches it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_seek_history(scene: *mut DmScene, mesh_id: u64, position: u64) -> i32 {
    catch_ffi_panic("dm_mesh_seek_history", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        i32::from(mesh.seek_history(position))
    })
}

/// Takes back all steps after a position as if they had never been done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_cancel_history(scene: *mut DmScene, mesh_id: u64, position: u64) -> i32 {
    catch_ffi_panic("dm_mesh_cancel_history", FfiFallback::ffi_fallback(), || {
        if scene.is_null() {
            return 0;
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
            return 0;
        };
        mesh.cancel_history(position);
        1
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_capture_rest_pose(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_skin_capture_rest_pose", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.capture_skin_rest_pose();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_set_vertex_weight(
    scene: *mut DmScene,
    mesh_id: u64,
    vertex: u32,
    bone_id: u16,
    weight: f32,
) -> i32 {
    catch_ffi_panic("dm_skin_set_vertex_weight", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let vc = mesh.geom.vertex_count();
    SkinData::set_vertex_weight(&mut mesh.attrs, vc, vertex, bone_id, weight);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_evaluate_lbs(
    scene: *mut DmScene,
    mesh_id: u64,
    bones: *const BoneMat3x4,
    bone_count: u32,
) -> i32 {
    catch_ffi_panic("dm_skin_evaluate_lbs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bones.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let slice = unsafe { slice::from_raw_parts(bones, bone_count as usize) };
    i32::from(mesh.evaluate_skin_lbs(slice))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_evaluate_dqs(
    scene: *mut DmScene,
    mesh_id: u64,
    bones: *const DualQuat,
    bone_count: u32,
) -> i32 {
    catch_ffi_panic("dm_skin_evaluate_dqs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bones.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let slice = unsafe { slice::from_raw_parts(bones, bone_count as usize) };
    i32::from(mesh.evaluate_skin_dqs(slice))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_ingest_tessellation(
    scene: *mut DmScene,
    body_id: u64,
    positions_xyz: *const f32,
    normals_xyz: *const f32,
    vert_count: u32,
    tri_indices: *const u32,
    tri_cad_face_ids: *const u32,
    tri_count: u32,
) -> u64 {
    catch_ffi_panic("dm_cad_ingest_tessellation", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || positions_xyz.is_null() || tri_indices.is_null() || tri_cad_face_ids.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let pos = unsafe { slice::from_raw_parts(positions_xyz, vert_count as usize * 3) };
    let norms = if normals_xyz.is_null() {
        None
    } else {
        Some(unsafe { slice::from_raw_parts(normals_xyz, vert_count as usize * 3) })
    };
    let tris = unsafe { slice::from_raw_parts(tri_indices, tri_count as usize * 3) };
    let cad_faces = unsafe { slice::from_raw_parts(tri_cad_face_ids, tri_count as usize) };

    let mut mesh = Mesh::from_parts("CadBody", dittomesh_core::geometry::GeometryStore::default(), None);
    mesh.ingest_cad_tessellation(body_id, pos, norms, tris, cad_faces);
    mesh.ray_bvh.invalidate();
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_vertex_colors(
    scene: *mut DmScene,
    mesh_id: u64,
    rgba_floats: *const f32,
    vert_count: u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_set_vertex_colors", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || rgba_floats.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let expected = mesh.geom.vertex_count();
    if vert_count as usize != expected {
        return 0;
    }
    let cols = unsafe { slice::from_raw_parts(rgba_floats.cast::<[f32; 4]>(), expected) }.to_vec();
    mesh.attrs.set_column(
        dittomesh_core::attr::AttrDomain::Vertex,
        dittomesh_core::attr::semantic::COLOR0,
        dittomesh_core::attr::AttrColumn::Vec4(cols),
    );
    mesh.note_new_colors();
    1
})
}

/// Sets per-triangle-corner RGBA colors (`3 * tri_count` corners) so multi-color 3MF triangle
/// boundaries stay razor-sharp when baked into Paint layers (also syncs averaged vertex colors).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_corner_colors(
    scene: *mut DmScene,
    mesh_id: u64,
    rgba_floats: *const f32,
    corner_count: u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_set_corner_colors", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || rgba_floats.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let expected = mesh.geom.tri_count() * 3;
    if corner_count as usize != expected || expected == 0 {
        return 0;
    }
    let raw = unsafe { slice::from_raw_parts(rgba_floats, expected * 4) };
    i32::from(mesh.set_corner_colors(raw.as_chunks::<4>().0.to_vec()))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_provenance_of_face(
    scene: *const DmScene,
    mesh_id: u64,
    mesh_face: u32,
) -> DmCadFaceRef {
    catch_ffi_panic("dm_cad_provenance_of_face", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return DmCadFaceRef::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return DmCadFaceRef::default();
    };
    match mesh.cad_provenance_of_face(mesh_face) {
        Some(r) => DmCadFaceRef {
            body_id: r.body_id,
            face_id: r.face_id,
            valid: 1,
        },
        None => DmCadFaceRef::default(),
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cad_select_by_face(
    scene: *mut DmScene,
    mesh_id: u64,
    body_id: u64,
    cad_face_id: u32,
) -> u32 {
    catch_ffi_panic("dm_cad_select_by_face", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.select_by_cad_face(body_id, cad_face_id)
})
}

// ============================================================================
// Blender 5 Sculpt, Multires, Edit Mode, Booleans & Shape Keys FFI
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_add_primitive(
    scene: *mut DmScene,
    mesh_id: u64,
    prim_kind: u32,
    cx: f32,
    cy: f32,
    cz: f32,
    size: f32,
    subdivisions: u32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_add_primitive", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    let kind = match prim_kind {
        1 => SculptPrimitiveKind::Icosphere,
        2 => SculptPrimitiveKind::Cylinder,
        3 => SculptPrimitiveKind::Cone,
        4 => SculptPrimitiveKind::Torus,
        _ => SculptPrimitiveKind::Cube,
    };
    mesh.sculpt_add_primitive(kind, [cx, cy, cz], size, subdivisions)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mesh_fairing(
    scene: *mut DmScene,
    mesh_id: u64,
    tangency_c1: u32,
    iterations: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_mesh_fairing", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mesh_fairing(tangency_c1 != 0, iterations)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_line_trim(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32, oy: f32, oz: f32,
    nx: f32, ny: f32, nz: f32,
    fill_cap: u32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_line_trim", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.line_trim([ox, oy, oz], [nx, ny, nz], fill_cap != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_box_trim(
    scene: *mut DmScene,
    mesh_id: u64,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_box_trim", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.box_trim([min_x, min_y, min_z], [max_x, max_y, max_z])
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_face_set_init_loose(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_sculpt_face_set_init_loose", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.face_set_init_from_loose_parts()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_face_set_hide_toggle(scene: *mut DmScene, mesh_id: u64, keep_face_set: i32) -> u32 {
    catch_ffi_panic("dm_sculpt_face_set_hide_toggle", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.face_set_hide_toggle(keep_face_set)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_visibility_reveal_all(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_visibility_reveal_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.visibility_reveal_all();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_conform_base(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_multires_conform_base", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.multires_conform_base())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_apply_base(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_multires_apply_base", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.multires_apply_base())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_multires_rebuild_subdivisions(scene: *mut DmScene, mesh_id: u64, max_levels: u32) -> u32 {
    catch_ffi_panic("dm_multires_rebuild_subdivisions", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.multires_rebuild_subdivisions(max_levels)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_make_face(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_make_face", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.make_edge_or_face()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_connect_vertex_path(scene: *mut DmScene, mesh_id: u64, v_start: u32, v_end: u32) -> EditResult {
    catch_ffi_panic("dm_edit_connect_vertex_path", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.connect_vertex_path(v_start, v_end)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_grid_fill(scene: *mut DmScene, mesh_id: u64, span: u32, offset: i32) -> EditResult {
    catch_ffi_panic("dm_edit_grid_fill", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.grid_fill(span, offset)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_edge_slide(scene: *mut DmScene, mesh_id: u64, factor: f32, clamp: u32, even: u32) -> u32 {
    catch_ffi_panic("dm_edit_edge_slide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.edge_slide(factor, clamp != 0, even != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_loop_cut_multi(scene: *mut DmScene, mesh_id: u64, start_edge: u32, cuts: u32, offset: f32) -> EditResult {
    catch_ffi_panic("dm_edit_loop_cut_multi", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.loop_cut_multi(start_edge, cuts, offset)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_extrude_individual_faces(scene: *mut DmScene, mesh_id: u64, distance: f32) -> EditResult {
    catch_ffi_panic("dm_edit_extrude_individual_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.extrude_individual_faces(distance)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_extrude_manifold(scene: *mut DmScene, mesh_id: u64, distance: f32) -> EditResult {
    catch_ffi_panic("dm_edit_extrude_manifold", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.extrude_manifold(distance)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_dissolve_selected_vertices(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_dissolve_selected_vertices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.dissolve_selected_vertices()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_dissolve_selected_faces(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_dissolve_selected_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.dissolve_selected_faces()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_collapse_selected_edges(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_collapse_selected_edges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.collapse_selected_edges()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_edge_split_selected(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_edge_split_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.edge_split_selected()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_rip_selected_vertices(scene: *mut DmScene, mesh_id: u64, ox: f32, oy: f32, oz: f32, fill: u32) -> EditResult {
    catch_ffi_panic("dm_edit_rip_selected_vertices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.rip_selected_vertices([ox, oy, oz], fill != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_triangulate_faces(scene: *mut DmScene, mesh_id: u64, method: u32) -> EditResult {
    catch_ffi_panic("dm_edit_triangulate_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    let m = match method {
        1 => TriangulateMethod::Clip,
        2 => TriangulateMethod::Beauty,
        _ => TriangulateMethod::Fixed,
    };
    mesh.triangulate_faces(m)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_convex_hull(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_edit_convex_hull", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.convex_hull()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_symmetrize(scene: *mut DmScene, mesh_id: u64, axis: u32, weld_threshold: f32) -> EditResult {
    catch_ffi_panic("dm_edit_symmetrize", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.symmetrize_mesh(axis, weld_threshold)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_symmetrize_ex(
    scene: *mut DmScene,
    mesh_id: u64,
    axis_mask: u32,
    radial_axis: u32,
    radial_count: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    weld_threshold: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_symmetrize_ex", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.symmetrize_mesh_with_symmetry(axis_mask, radial_axis, radial_count, [ox, oy, oz], weld_threshold)
})
}

fn with_mesh_pair_mut<R>(
    scene: &mut Scene,
    dst_id: u64,
    src_id: u64,
    f: impl FnOnce(&mut Mesh, Option<&Mesh>) -> R,
) -> Option<R> {
    if src_id == 0 || src_id == dst_id {
        return scene.meshes.get_mut(&dst_id).map(|dst| f(dst, None));
    }
    let mut dst = scene.meshes.remove(&dst_id)?;
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let src = scene.meshes.get(&src_id);
        f(&mut dst, src)
    }));
    scene.meshes.insert(dst_id, dst);
    match res {
        Ok(v) => Some(v),
        Err(e) => std::panic::resume_unwind(e),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_boolean(scene: *mut DmScene, mesh_a: u64, mesh_b: u64, boolean_op: u32) -> EditResult {
    catch_ffi_panic("dm_mesh_boolean", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let inner = unsafe { &mut (*scene).inner };
    let op = match boolean_op {
        1 => BooleanOp::Difference,
        2 => BooleanOp::Intersect,
        _ => BooleanOp::Union,
    };
    if mesh_a == mesh_b {
        let Some(geom_b) = inner.get(mesh_b).map(|m| m.geom.clone()) else { return EditResult::default(); };
        let Some(ma) = inner.get_mut(mesh_a) else { return EditResult::default(); };
        return ma.mesh_boolean(&geom_b, op);
    }
    with_mesh_pair_mut(inner, mesh_a, mesh_b, |ma, mb| {
        let Some(mb) = mb else { return EditResult::default(); };
        ma.mesh_boolean(&mb.geom, op)
    })
    .unwrap_or_default()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_add_from_current(
    scene: *mut DmScene,
    mesh_id: u64,
    name_utf8: *const u8,
    name_len: usize,
) -> u32 {
    catch_ffi_panic("dm_shapekey_add_from_current", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    let name = if name_utf8.is_null() || name_len == 0 {
        "Key"
    } else {
        let bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
        std::str::from_utf8(bytes).unwrap_or("Key")
    };
    mesh.add_shape_key_from_current(name) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_set_weight(scene: *mut DmScene, mesh_id: u64, key_idx: u32, weight: f32) -> i32 {
    catch_ffi_panic("dm_shapekey_set_weight", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.shape_keys.set_weight(key_idx as usize, weight))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_evaluate(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_shapekey_evaluate", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.evaluate_shape_keys())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_capture_basis(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_shapekey_capture_basis", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.shape_keys.capture_basis(&mesh.geom);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_reset_to_basis(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_shapekey_reset_to_basis", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.shape_keys.reset_to_basis(&mut mesh.geom, &mut mesh.pbvh, &mut mesh.dirty))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_shapekey_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.shape_keys.keys.len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_set_muted(
    scene: *mut DmScene,
    mesh_id: u64,
    key_idx: u32,
    muted: u32,
) -> i32 {
    catch_ffi_panic("dm_shapekey_set_muted", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if !mesh.shape_keys.set_muted(key_idx as usize, muted != 0) {
        return 0;
    }
    i32::from(mesh.evaluate_shape_keys())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_remove(scene: *mut DmScene, mesh_id: u64, key_idx: u32) -> i32 {
    catch_ffi_panic("dm_shapekey_remove", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if !mesh.shape_keys.remove_key(key_idx as usize) {
        return 0;
    }
    mesh.evaluate_shape_keys();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_bake_mix(
    scene: *mut DmScene,
    mesh_id: u64,
    name_utf8: *const u8,
    name_len: usize,
) -> u32 {
    catch_ffi_panic("dm_shapekey_bake_mix", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    let name = if name_utf8.is_null() || name_len == 0 {
        "Mix"
    } else {
        let bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
        std::str::from_utf8(bytes).unwrap_or("Mix")
    };
    mesh.shape_keys.bake_mix_to_new_key(name).map_or(u32::MAX, |i| i as u32)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shapekey_get_info(
    scene: *const DmScene,
    mesh_id: u64,
    key_idx: u32,
    out_weight: *mut f32,
    out_muted: *mut u32,
    out_name_utf8: *mut u8,
    name_cap: usize,
) -> i32 {
    catch_ffi_panic("dm_shapekey_get_info", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return -1; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return -1; };
    let Some(key) = mesh.shape_keys.keys.get(key_idx as usize) else { return -1; };
    if !out_weight.is_null() {
        unsafe { *out_weight = key.weight; }
    }
    if !out_muted.is_null() {
        unsafe { *out_muted = u32::from(key.muted); }
    }
    let bytes = key.name.as_bytes();
    let copy_len = bytes.len().min(name_cap);
    if !out_name_utf8.is_null() && copy_len > 0 {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_name_utf8, copy_len); }
    }
    copy_len as i32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_add(scene: *mut DmScene, mesh_id: u64, name_utf8: *const u8, name_len: usize) -> u32 {
    catch_ffi_panic("dm_sculpt_layer_add", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    let name = if name_utf8.is_null() || name_len == 0 {
        "Layer"
    } else {
        let bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
        std::str::from_utf8(bytes).unwrap_or("Layer")
    };
    mesh.sculpt_layer_add(name) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_sculpt_layer_count", FfiFallback::ffi_fallback(), || {
    let mesh = (unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id));
    mesh.map_or(0, dittomesh_core::Mesh::sculpt_layer_count)
})
}

/// The layer that strokes go to, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_active(scene: *const DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_active", -1, || {
    let mesh = (unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id));
    mesh.and_then(|mesh| mesh.sculpt_layers.active_layer).map_or(-1, |layer| layer as i32)
})
}

/// Returns 0 if there is no such layer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_get(
    scene: *const DmScene,
    mesh_id: u64,
    layer_idx: u32,
    out_strength: *mut f32,
    out_muted: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_get", FfiFallback::ffi_fallback(), || {
    let mesh = (unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id));
    let Some(layer) = mesh.and_then(|mesh| mesh.sculpt_layers.layers.get(layer_idx as usize)) else { return 0 };
    if !out_strength.is_null() { unsafe { *out_strength = layer.strength; } }
    if !out_muted.is_null() { unsafe { *out_muted = u32::from(layer.muted); } }
    1
})
}

/// Copies the name with a closing zero and returns its length. Without a buffer, returns the length that it needs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_name(scene: *const DmScene, mesh_id: u64, layer_idx: u32, out_utf8: *mut u8, cap: u32) -> u32 {
    catch_ffi_panic("dm_sculpt_layer_name", FfiFallback::ffi_fallback(), || {
    let mesh = (unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id));
    let Some(layer) = mesh.and_then(|mesh| mesh.sculpt_layers.layers.get(layer_idx as usize)) else { return 0 };
    unsafe { copy_utf8_to_c(&layer.name, out_utf8, cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_record_active(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_record_active", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.sculpt_layer_record_active())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_set_strength(scene: *mut DmScene, mesh_id: u64, layer_idx: u32, strength: f32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_set_strength", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.change_sculpt_layers(|layers| layers.set_strength(layer_idx as usize, strength)))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_evaluate(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_evaluate", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.sculpt_layer_evaluate())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_set_muted(scene: *mut DmScene, mesh_id: u64, layer_idx: u32, muted: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_set_muted", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.change_sculpt_layers(|layers| layers.set_muted(layer_idx as usize, muted != 0)))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_merge_down(scene: *mut DmScene, mesh_id: u64, layer_idx: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_merge_down", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if !mesh.change_sculpt_layers(|layers| layers.merge_down(layer_idx as usize)) {
        return 0;
    }
    i32::from(mesh.sculpt_layer_evaluate())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_bake_all(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_bake_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.sculpt_layers.bake_all(&mut mesh.geom, &mut mesh.pbvh, &mut mesh.dirty))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_remove(scene: *mut DmScene, mesh_id: u64, layer_idx: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_remove", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if !mesh.change_sculpt_layers(|layers| layers.remove_layer(layer_idx as usize)) {
        return 0;
    }
    i32::from(mesh.sculpt_layer_evaluate())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_move(scene: *mut DmScene, mesh_id: u64, from_idx: u32, to_idx: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_move", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if !mesh.change_sculpt_layers(|layers| layers.move_layer(from_idx as usize, to_idx as usize)) {
        return 0;
    }
    i32::from(mesh.sculpt_layer_evaluate())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_layer_set_active(scene: *mut DmScene, mesh_id: u64, layer_idx: u32) -> i32 {
    catch_ffi_panic("dm_sculpt_layer_set_active", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.change_sculpt_layers(|layers| layers.set_active_layer(layer_idx as usize)))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_by_face_set(scene: *mut DmScene, mesh_id: u64, face_set_id: i32, value: f32) -> u32 {
    catch_ffi_panic("dm_sculpt_mask_by_face_set", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_by_face_set(face_set_id, value)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_topology_rake(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32,
    cy: f32,
    cz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    radius: f32,
    strength: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_topology_rake", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.sculpt_topology_rake([cx, cy, cz], [dx, dy, dz], radius, strength)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_by_cavity(scene: *mut DmScene, mesh_id: u64, factor: f32, invert: u32) -> u32 {
    catch_ffi_panic("dm_sculpt_mask_by_cavity", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_by_cavity(factor, invert != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_by_normal(scene: *mut DmScene, mesh_id: u64, nx: f32, ny: f32, nz: f32, power: f32) -> u32 {
    catch_ffi_panic("dm_sculpt_mask_by_normal", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_by_normal([nx, ny, nz], power)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_unwrap_lscm(scene: *mut DmScene, mesh_id: u64, margin: f32, relax_iters: u32) -> u32 {
    catch_ffi_panic("dm_uv_unwrap_lscm", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_unwrap_lscm(margin, relax_iters)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_smart_project(scene: *mut DmScene, mesh_id: u64, angle_limit_rad: f32, margin: f32) -> u32 {
    catch_ffi_panic("dm_uv_smart_project", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Smart UV Project");
    mesh.uv_smart_project(angle_limit_rad, margin)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_relax(scene: *mut DmScene, mesh_id: u64, iterations: u32) -> u32 {
    catch_ffi_panic("dm_uv_relax", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Relax UVs");
    mesh.uv_relax_minimize_stretch(iterations)
})
}

pub struct DmTextureSet {
    pub inner: dittomesh_core::UdimTextureSet,
}

#[inline]
fn paint_blend_from_u32(v: u32) -> dittomesh_core::PaintBlendMode {
    use dittomesh_core::PaintBlendMode::*;
    match v {
        1 => Add, 2 => Subtract, 3 => Multiply, 4 => Screen, 5 => Overlay,
        6 => Darken, 7 => Lighten, 8 => ColorDodge, 9 => ColorBurn,
        10 => EraseAlpha, 11 => AddAlpha, _ => Mix,
    }
}

#[inline]
fn paint_brush_from_u32(v: u32) -> dittomesh_core::PaintBrushKind {
    use dittomesh_core::PaintBrushKind::*;
    match v {
        1 => Blur, 2 => Smear, 3 => Average, 4 => Sharpen, 5 => Clone, 6 => Fill, 7 => Mask, _ => Draw,
    }
}

#[inline]
fn weight_blend_from_u32(v: u32) -> dittomesh_core::WeightBlendMode {
    use dittomesh_core::WeightBlendMode::*;
    match v {
        1 => Add, 2 => Subtract, 3 => Multiply, 4 => Lighten, 5 => Darken, _ => Mix,
    }
}

#[inline]
fn weight_brush_from_u32(v: u32) -> dittomesh_core::WeightBrushKind {
    use dittomesh_core::WeightBrushKind::*;
    match v {
        1 => Blur, 2 => Average, 3 => Smear, _ => Draw,
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_transform(
    scene: *mut DmScene, mesh_id: u64,
    px: f32, py: f32, pz: f32,
    tx: f32, ty: f32, tz: f32,
    ax: f32, ay: f32, az: f32, angle_rad: f32,
    sx: f32, sy: f32, sz: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.sculpt_transform([px, py, pz], [tx, ty, tz], [ax, ay, az], angle_rad, [sx, sy, sz])
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_dyntopo_flood_fill(
    scene: *mut DmScene, mesh_id: u64, target_edge_length: f32, max_passes: u32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_dyntopo_flood_fill", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    let (_, _, local_length) = world_to_local_sculpt(mesh, [0.0; 3], [0.0, 1.0, 0.0], target_edge_length);
    mesh.dyntopo_detail_flood_fill(local_length, max_passes)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_offset_edge_loop_slide(scene: *mut DmScene, mesh_id: u64, factor: f32) -> EditResult {
    catch_ffi_panic("dm_edit_offset_edge_loop_slide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.offset_edge_loop_slide(factor)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_smooth_vertices(scene: *mut DmScene, mesh_id: u64, factor: f32, iterations: u32) -> u32 {
    catch_ffi_panic("dm_edit_smooth_vertices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Smooth Vertices");
    mesh.edit_smooth_vertices(factor, iterations, [true, true, true])
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_laplacian_smooth(scene: *mut DmScene, mesh_id: u64, lambda: f32, iterations: u32, preserve_volume: u32) -> u32 {
    catch_ffi_panic("dm_edit_laplacian_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Laplacian Smooth");
    mesh.edit_laplacian_smooth(lambda, iterations, preserve_volume != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_wireframe_faces(scene: *mut DmScene, mesh_id: u64, thickness: f32, depth: f32) -> EditResult {
    catch_ffi_panic("dm_edit_wireframe_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.edit_wireframe_faces(thickness, depth)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_edit_custom_normals(
    scene: *mut DmScene, mesh_id: u64, op: u32,
    tx: f32, ty: f32, tz: f32, ax: f32, ay: f32, az: f32, angle_rad: f32,
) -> u32 {
    catch_ffi_panic("dm_edit_custom_normals", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    use dittomesh_core::CustomNormalOp::*;
    let cop = match op { 1 => AverageAreaWeighted, 2 => PointToTarget, 3 => Rotate, 4 => Reset, _ => SetFromFaces };
    mesh.edit_custom_normals(cop, [tx, ty, tz], [ax, ay, az], angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_unwrap_slim(scene: *mut DmScene, mesh_id: u64, iterations: u32, margin: f32) -> u32 {
    catch_ffi_panic("dm_uv_unwrap_slim", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("SLIM UV Unwrap");
    mesh.uv_unwrap_slim(iterations, margin) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_unwrap_pelt(
    scene: *mut DmScene,
    mesh_id: u64,
    iterations: u32,
    margin: f32,
    stretcher_tension: f32,
) -> u32 {
    catch_ffi_panic("dm_uv_unwrap_pelt", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_unwrap_pelt(iterations, margin, stretcher_tension) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_lightmap_pack(scene: *mut DmScene, mesh_id: u64, margin: f32) -> u32 {
    catch_ffi_panic("dm_uv_lightmap_pack", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_lightmap_pack(margin) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_follow_active_quads(scene: *mut DmScene, mesh_id: u64, active_face: u32) -> u32 {
    catch_ffi_panic("dm_uv_follow_active_quads", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_follow_active_quads(active_face) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_auto_seams(scene: *mut DmScene, mesh_id: u64, angle_deg: f32) -> u32 {
    catch_ffi_panic("dm_uv_auto_seams", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Auto UV Seams");
    mesh.uv_auto_seams(angle_deg)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_seams_from_islands(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_uv_seams_from_islands", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Seams From Islands");
    mesh.uv_seams_from_islands()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_pack_udim(scene: *mut DmScene, mesh_id: u64, tile_count: u32, margin: f32) -> u32 {
    catch_ffi_panic("dm_uv_pack_udim", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.push_undo_snapshot("Pack UVs");
    mesh.uv_pack_udim(tile_count, margin) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_average_islands_scale(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_uv_average_islands_scale", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_average_islands_scale() as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_uv_sculpt_dab(
    scene: *mut DmScene, mesh_id: u64, brush: u32,
    cu: f32, cv: f32, du: f32, dv: f32, radius: f32, strength: f32, falloff: u32, lock_borders: u32,
) -> u32 {
    catch_ffi_panic("dm_uv_sculpt_dab", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let b = match brush { 1 => dittomesh_core::UvSculptBrush::Relax, 2 => dittomesh_core::UvSculptBrush::Pinch, _ => dittomesh_core::UvSculptBrush::Grab };
    mesh.uv_sculpt_dab(b, [cu, cv], [du, dv], radius, strength, falloff_from_u32(falloff), lock_borders != 0) as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_paint_vertex_dab(
    scene: *mut DmScene, mesh_id: u64,
    cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32,
    brush_kind: u32, blend_mode: u32, falloff: u32,
    r: f32, g: f32, b: f32, a: f32,
    radius: f32, strength: f32, symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_paint_vertex_dab", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let params = dittomesh_core::PaintBrushParams {
        kind: paint_brush_from_u32(brush_kind),
        blend: paint_blend_from_u32(blend_mode),
        falloff: falloff_from_u32(falloff),
        color: [r, g, b, a],
        radius,
        strength,
        symmetry: SymmetryFlags(symmetry),
        ..Default::default()
    };
    mesh.vertex_paint_dab([cx, cy, cz], [nx, ny, nz], [0.0; 3], params, None)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_paint_vertex_gradient(
    scene: *mut DmScene, mesh_id: u64,
    p0x: f32, p0y: f32, p0z: f32, p1x: f32, p1y: f32, p1z: f32,
    r0: f32, g0: f32, b0: f32, a0: f32,
    r1: f32, g1: f32, b1: f32, a1: f32,
    gradient_kind: u32, strength: f32, blend_mode: u32,
) -> u32 {
    catch_ffi_panic("dm_paint_vertex_gradient", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let gk = if gradient_kind == 1 { dittomesh_core::GradientKind::Radial } else { dittomesh_core::GradientKind::Linear };
    mesh.vertex_paint_gradient([p0x, p0y, p0z], [p1x, p1y, p1z], [r0, g0, b0, a0], [r1, g1, b1, a1], gk, strength, paint_blend_from_u32(blend_mode))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_paint_vertex_dirty_colors(
    scene: *mut DmScene, mesh_id: u64,
    blur_strength: f32, blur_iterations: u32, highlight_angle_rad: f32, dirt_angle_rad: f32, dirt_only: u32,
) -> u32 {
    catch_ffi_panic("dm_paint_vertex_dirty_colors", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.vertex_paint_dirty_colors(blur_strength, blur_iterations, highlight_angle_rad, dirt_angle_rad, dirt_only != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_texture_set_create(width: u32, height: u32, r: f32, g: f32, b: f32, a: f32) -> *mut DmTextureSet {
    catch_ffi_panic("dm_texture_set_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmTextureSet {
        inner: dittomesh_core::UdimTextureSet::new_single(width, height, [r, g, b, a]),
    }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_texture_set_destroy(tex: *mut DmTextureSet) {
    catch_ffi_panic("dm_texture_set_destroy", FfiFallback::ffi_fallback(), || {
    if !tex.is_null() {
        drop(unsafe { Box::from_raw(tex) });
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_texture_set_add_tile(
    tex: *mut DmTextureSet, udim: u32, width: u32, height: u32, r: f32, g: f32, b: f32, a: f32,
) -> i32 {
    catch_ffi_panic("dm_texture_set_add_tile", FfiFallback::ffi_fallback(), || {
    if tex.is_null() { return 0; }
    unsafe { (*tex).inner.add_tile(udim, width, height, [r, g, b, a]); }
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_paint_texture_3d_dab(
    scene: *const DmScene, mesh_id: u64, tex: *mut DmTextureSet,
    cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32,
    brush_kind: u32, blend_mode: u32, falloff: u32,
    r: f32, g: f32, b: f32, a: f32,
    radius: f32, strength: f32, symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_paint_texture_3d_dab", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || tex.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let params = dittomesh_core::PaintBrushParams {
        kind: paint_brush_from_u32(brush_kind),
        blend: paint_blend_from_u32(blend_mode),
        falloff: falloff_from_u32(falloff),
        color: [r, g, b, a],
        radius,
        strength,
        symmetry: SymmetryFlags(symmetry),
        ..Default::default()
    };
    mesh.texture_paint_3d_dab(unsafe { &mut (*tex).inner }, [cx, cy, cz], [nx, ny, nz], params, None)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_paint_texture_dilate_seams(
    scene: *const DmScene, mesh_id: u64, tex: *mut DmTextureSet, margin_px: u32,
) -> i32 {
    catch_ffi_panic("dm_paint_texture_dilate_seams", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || tex.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.dilate_uv_seams(unsafe { &mut (*tex).inner }, margin_px);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_paint_bake_vertex_to_texture(
    scene: *const DmScene, mesh_id: u64, tex: *mut DmTextureSet, seam_bleed_px: u32,
) -> u32 {
    catch_ffi_panic("dm_paint_bake_vertex_to_texture", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || tex.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.bake_vertex_colors_to_texture(unsafe { &mut (*tex).inner }, seam_bleed_px)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_weight_paint_dab(
    scene: *mut DmScene, mesh_id: u64,
    cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32,
    group: u16, mirror_group: i32,
    brush_kind: u32, blend_mode: u32, falloff: u32,
    target_weight: f32, radius: f32, strength: f32,
    auto_normalize: u32, x_mirror: u32,
) -> u32 {
    catch_ffi_panic("dm_weight_paint_dab", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let params = dittomesh_core::WeightBrushParams {
        kind: weight_brush_from_u32(brush_kind),
        blend: weight_blend_from_u32(blend_mode),
        falloff: falloff_from_u32(falloff),
        group,
        mirror_group: if mirror_group >= 0 { Some(mirror_group as u16) } else { None },
        target_weight,
        radius,
        strength,
        auto_normalize: auto_normalize != 0,
        x_mirror: x_mirror != 0,
        ..Default::default()
    };
    mesh.weight_paint_dab([cx, cy, cz], [nx, ny, nz], [0.0; 3], &params)
})
}

/// Draws the mesh in a heatmap of the weights of `group_id` (`0.0` blue -> `0.25` cyan -> `0.5` green -> `0.75` yellow -> `1.0` red),
/// or in its own colours again when `group_id < 0`. The vertex colours of the mesh stay as they are.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_preview_to_color0(
    scene: *mut DmScene,
    mesh_id: u64,
    group_id: i32,
) -> i32 {
    catch_ffi_panic("dm_weight_preview_to_color0", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if mesh.geom.vertex_count() == 0 { return 0; }
    mesh.show_weight_preview(if group_id < 0 { None } else { Some(group_id as u16) });
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_weight_paint_gradient(
    scene: *mut DmScene, mesh_id: u64, group: u16,
    p0x: f32, p0y: f32, p0z: f32, p1x: f32, p1y: f32, p1z: f32,
    w0: f32, w1: f32, gradient_kind: u32, strength: f32, blend_mode: u32, auto_normalize: u32,
) -> u32 {
    catch_ffi_panic("dm_weight_paint_gradient", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let gk = if gradient_kind == 1 { dittomesh_core::GradientKind::Radial } else { dittomesh_core::GradientKind::Linear };
    mesh.weight_paint_gradient(group, [p0x, p0y, p0z], [p1x, p1y, p1z], w0, w1, gk, strength, weight_blend_from_u32(blend_mode), auto_normalize != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_normalize_all(scene: *mut DmScene, mesh_id: u64, lock_active_group: i32) -> u32 {
    catch_ffi_panic("dm_weight_normalize_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.weight_normalize_all(if lock_active_group >= 0 { Some(lock_active_group as u16) } else { None })
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_mirror_group(
    scene: *mut DmScene, mesh_id: u64, src_group: u16, dst_group: u16, auto_normalize: u32,
) -> u32 {
    catch_ffi_panic("dm_weight_mirror_group", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.weight_mirror_group(src_group, dst_group, auto_normalize != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_clear_group(
    scene: *mut DmScene, mesh_id: u64, group: u16, auto_normalize: u32,
) -> u32 {
    catch_ffi_panic("dm_weight_clear_group", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.weight_clear_group(group, auto_normalize != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_smooth(
    scene: *mut DmScene, mesh_id: u64, group: u16, factor: f32, iterations: u32, expand: f32,
) -> u32 {
    catch_ffi_panic("dm_weight_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.weight_smooth(group, factor, iterations, expand)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_limit_total(scene: *mut DmScene, mesh_id: u64, max_influences: u32) -> u32 {
    catch_ffi_panic("dm_weight_limit_total", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.weight_limit_total(max_influences as usize)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_weight_transfer(scene: *mut DmScene, src_mesh_id: u64, dst_mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_weight_transfer", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || src_mesh_id == dst_mesh_id { return 0; }
    let inner = unsafe { &mut (*scene).inner };
    with_mesh_pair_mut(inner, dst_mesh_id, src_mesh_id, |dst, src| {
        let Some(src) = src else { return 0; };
        let out = dittomesh_core::weight_paint::weight_transfer(&src.geom, &src.attrs, &dst.geom, &mut dst.attrs);
        dst.invalidate_weight_preview();
        out
    })
    .unwrap_or(0)
})
}

// ============================================================================
// Full Blender 5.3+ Skeleton Rigging (FK/IK/Limits/Constraints/B-Bones/Skin)
// ============================================================================

pub struct DmSkeleton {
    inner: dittomesh_core::Skeleton,
    history: dittomesh_core::SkeletonHistory,
}

impl DmSkeleton {
    fn new(inner: dittomesh_core::Skeleton) -> Self {
        let history = dittomesh_core::SkeletonHistory::new(&inner);
        Self { inner, history }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_skeleton_create() -> *mut DmSkeleton {
    catch_ffi_panic("dm_skeleton_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmSkeleton::new(dittomesh_core::Skeleton::new("Skeleton"))))
})
}

/// A copy of the skeleton with its bones, which keep their numbers, and their pose. The copy starts a history of its own, and the
/// caller owns it. Null without a skeleton.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_duplicate(skel: *const DmSkeleton) -> *mut DmSkeleton {
    catch_ffi_panic("dm_skeleton_duplicate", FfiFallback::ffi_fallback(), || {
    unsafe { skel.as_ref() }.map_or(std::ptr::null_mut(), |skel| Box::into_raw(Box::new(DmSkeleton::new(skel.inner.clone()))))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_destroy(skel: *mut DmSkeleton) {
    catch_ffi_panic("dm_skeleton_destroy", FfiFallback::ffi_fallback(), || {
    if !skel.is_null() {
        drop(unsafe { Box::from_raw(skel) });
    }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_add_bone(
    skel: *mut DmSkeleton, parent_or_neg1: i32,
    hx: f32, hy: f32, hz: f32, tx: f32, ty: f32, tz: f32, roll: f32,
) -> u16 {
    catch_ffi_panic("dm_skeleton_add_bone", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return u16::MAX; }
    let s = unsafe { &mut (*skel).inner };
    let parent = if parent_or_neg1 >= 0 { Some(parent_or_neg1 as u16) } else { None };
    let idx = s.bones.len();
    s.add_bone(format!("Bone.{idx}"), parent, [hx, hy, hz], [tx, ty, tz], roll)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_subdivide_bone(skel: *mut DmSkeleton, bone_id: u16, cuts: u32) -> u32 {
    catch_ffi_panic("dm_skeleton_subdivide_bone", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    unsafe { (*skel).inner.subdivide_bone(bone_id, cuts).len() as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_symmetrize_x(skel: *mut DmSkeleton) -> u32 {
    catch_ffi_panic("dm_skeleton_symmetrize_x", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    unsafe { (*skel).inner.symmetrize_x() }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_recalculate_roll(
    skel: *mut DmSkeleton, mode: u32, cx: f32, cy: f32, cz: f32,
) -> u32 {
    catch_ffi_panic("dm_skeleton_recalculate_roll", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let m = match mode {
        0 => dittomesh_core::RollRecalcMode::GlobalPosX,
        1 => dittomesh_core::RollRecalcMode::GlobalNegX,
        2 => dittomesh_core::RollRecalcMode::GlobalPosY,
        3 => dittomesh_core::RollRecalcMode::GlobalNegY,
        4 => dittomesh_core::RollRecalcMode::GlobalPosZ,
        5 => dittomesh_core::RollRecalcMode::GlobalNegZ,
        _ => dittomesh_core::RollRecalcMode::Cursor,
    };
    unsafe { (*skel).inner.recalculate_roll(m, [cx, cy, cz]) }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_set_pose_trs(
    skel: *mut DmSkeleton, bone_id: u16,
    tx: f32, ty: f32, tz: f32, rx: f32, ry: f32, rz: f32, rw: f32, sx: f32, sy: f32, sz: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_set_pose_trs", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let s = unsafe { &mut (*skel).inner };
    let Some(b) = s.bones.get_mut(bone_id as usize) else { return 0; };
    b.pose_location = [tx, ty, tz];
    b.pose_rotation = [rx, ry, rz, rw];
    b.pose_scale = [sx, sy, sz];
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_set_ik_limits(
    skel: *mut DmSkeleton, bone_id: u16,
    lock_mask: u32, use_limit_mask: u32,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
    stiff_x: f32, stiff_y: f32, stiff_z: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_set_ik_limits", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let s = unsafe { &mut (*skel).inner };
    let Some(b) = s.bones.get_mut(bone_id as usize) else { return 0; };
    b.ik_limits = dittomesh_core::IkLimits {
        lock: [(lock_mask & 1) != 0, (lock_mask & 2) != 0, (lock_mask & 4) != 0],
        use_limit: [(use_limit_mask & 1) != 0, (use_limit_mask & 2) != 0, (use_limit_mask & 4) != 0],
        min_rad: [min_x, min_y, min_z],
        max_rad: [max_x, max_y, max_z],
        stiffness: [stiff_x, stiff_y, stiff_z],
    };
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_add_ik_constraint(
    skel: *mut DmSkeleton, tip_bone: u16,
    tx: f32, ty: f32, tz: f32,
    has_pole: u32, px: f32, py: f32, pz: f32,
    chain_len: u32, iterations: u32, allow_stretch: u32, influence: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_add_ik_constraint", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let s = unsafe { &mut (*skel).inner };
    let Some(b) = s.bones.get_mut(tip_bone as usize) else { return 0; };
    b.constraints.push(dittomesh_core::BoneConstraint::Ik {
        target_pos: [tx, ty, tz],
        pole_target: if has_pole != 0 { Some([px, py, pz]) } else { None },
        chain_len,
        iterations,
        allow_stretch: allow_stretch != 0,
        influence,
    });
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_add_floor_constraint(
    skel: *mut DmSkeleton, bone_id: u16,
    ox: f32, oy: f32, oz: f32, nx: f32, ny: f32, nz: f32, offset: f32, influence: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_add_floor_constraint", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let s = unsafe { &mut (*skel).inner };
    let Some(b) = s.bones.get_mut(bone_id as usize) else { return 0; };
    b.constraints.push(dittomesh_core::BoneConstraint::Floor {
        plane_origin: [ox, oy, oz],
        plane_normal: [nx, ny, nz],
        offset,
        influence,
    });
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_set_bbone(
    skel: *mut DmSkeleton, bone_id: u16, segments: u32,
    curve_in_x: f32, curve_in_z: f32, curve_out_x: f32, curve_out_z: f32,
    ease_in: f32, ease_out: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_set_bbone", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let s = unsafe { &mut (*skel).inner };
    let Some(b) = s.bones.get_mut(bone_id as usize) else { return 0; };
    b.bbone.segments = segments.clamp(1, 32);
    b.bbone.curve_in_x = curve_in_x;
    b.bbone.curve_in_z = curve_in_z;
    b.bbone.curve_out_x = curve_out_x;
    b.bbone.curve_out_z = curve_out_z;
    b.bbone.ease_in = ease_in;
    b.bbone.ease_out = ease_out;
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_compute_envelope_weights(
    skel: *const DmSkeleton, scene: *mut DmScene, mesh_id: u64,
) -> i32 {
    catch_ffi_panic("dm_skeleton_compute_envelope_weights", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let ok = unsafe { (*skel).inner.compute_envelope_weights(&mesh.geom, &mut mesh.attrs) };
    mesh.invalidate_weight_preview();
    if ok { mesh.skin.capture_rest_pose(&mesh.geom); 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_evaluate_and_skin(
    skel: *const DmSkeleton, scene: *mut DmScene, mesh_id: u64, use_dqs: u32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_evaluate_and_skin", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let pose = unsafe { (*skel).inner.evaluate() };
    i32::from(if use_dqs != 0 { mesh.evaluate_skin_dqs(&pose.skin_dqs) } else { mesh.evaluate_skin_lbs(&pose.skin_lbs) })
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_deform_bbones(
    skel: *const DmSkeleton, scene: *mut DmScene, mesh_id: u64,
) -> i32 {
    catch_ffi_panic("dm_skeleton_deform_bbones", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.deform_with_bendy_bones(unsafe { &(*skel).inner }))
})
}

// ============================================================================
// Substance Designer Procedural Material Node Graph (DmMaterialGraph)
// ============================================================================

pub struct DmMaterialGraph {
    inner: dittomesh_core::MaterialGraph,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_mat_graph_create() -> *mut DmMaterialGraph {
    catch_ffi_panic("dm_mat_graph_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmMaterialGraph {
        inner: dittomesh_core::MaterialGraph::new("ProceduralGraph"),
    }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_destroy(graph: *mut DmMaterialGraph) {
    catch_ffi_panic("dm_mat_graph_destroy", FfiFallback::ffi_fallback(), || {
    if !graph.is_null() {
        drop(unsafe { Box::from_raw(graph) });
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_perlin(graph: *mut DmMaterialGraph, scale: u32, seed: u32) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_perlin", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Perlin", dittomesh_core::GraphNodeOp::PerlinNoise { scale, seed }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_fbm(
    graph: *mut DmMaterialGraph, scale: u32, octaves: u32, persistence: f32, ridged: u32, seed: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_fbm", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Fbm", dittomesh_core::GraphNodeOp::FbmNoise {
        scale, octaves, persistence, ridged: ridged != 0, seed,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_voronoi(
    graph: *mut DmMaterialGraph, scale: u32, jitter: f32, mode: u32, seed: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_voronoi", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let m = match mode {
        0 => dittomesh_core::VoronoiMode::F1,
        1 => dittomesh_core::VoronoiMode::F2,
        2 => dittomesh_core::VoronoiMode::EdgeDistance,
        _ => dittomesh_core::VoronoiMode::CellId,
    };
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Voronoi", dittomesh_core::GraphNodeOp::Voronoi { scale, jitter, mode: m, seed }) as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_graph_add_tile_generator(
    graph: *mut DmMaterialGraph, cols: u32, rows: u32, offset_row: f32,
    gap_x: f32, gap_y: f32, bevel: f32, luminance_random: f32, slope_random: f32, seed: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_tile_generator", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("TileGen", dittomesh_core::GraphNodeOp::TileGenerator {
        cols, rows, offset_row, gap_x, gap_y, bevel, luminance_random, slope_random, seed,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_flood_fill(
    graph: *mut DmMaterialGraph, input: u32, threshold: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_flood_fill", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("FloodFill", dittomesh_core::GraphNodeOp::FloodFill { input: input as usize, threshold }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_flood_fill_random(
    graph: *mut DmMaterialGraph, flood_fill: u32, color: u32, seed: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_flood_fill_random", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    let op = if color != 0 {
        dittomesh_core::GraphNodeOp::FloodFillToRandomColor { flood_fill: flood_fill as usize, seed }
    } else {
        dittomesh_core::GraphNodeOp::FloodFillToRandomGrayscale { flood_fill: flood_fill as usize, seed }
    };
    g.add_node("FFRandom", op) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_distance(
    graph: *mut DmMaterialGraph, mask: u32, source_or_neg1: i32, max_distance: f32, combine_source: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_distance", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Distance", dittomesh_core::GraphNodeOp::Distance {
        mask: mask as usize,
        source: if source_or_neg1 >= 0 { Some(source_or_neg1 as usize) } else { None },
        max_distance,
        combine_source: combine_source != 0,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_edge_detect(
    graph: *mut DmMaterialGraph, input: u32, edge_width: f32, roundness: f32, invert: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_edge_detect", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("EdgeDetect", dittomesh_core::GraphNodeOp::EdgeDetect {
        input: input as usize, edge_width, roundness, invert: invert != 0,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_slope_blur(
    graph: *mut DmMaterialGraph, input: u32, slope: u32, intensity: f32, samples: u32, mode: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_slope_blur", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let m = match mode {
        1 => dittomesh_core::SlopeBlurMode::Min,
        2 => dittomesh_core::SlopeBlurMode::Max,
        _ => dittomesh_core::SlopeBlurMode::Blur,
    };
    let g = unsafe { &mut (*graph).inner };
    g.add_node("SlopeBlur", dittomesh_core::GraphNodeOp::SlopeBlur {
        input: input as usize, slope: slope as usize, intensity, samples, mode: m,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_blend(
    graph: *mut DmMaterialGraph, base: u32, top: u32, mask_or_neg1: i32, mode: u32, opacity: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_blend", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Blend", dittomesh_core::GraphNodeOp::Blend {
        base: base as usize,
        top: top as usize,
        mask: if mask_or_neg1 >= 0 { Some(mask_or_neg1 as usize) } else { None },
        mode: dittomesh_core::LayerBlendMode::from_u32(mode),
        opacity,
    }) as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_graph_add_levels(
    graph: *mut DmMaterialGraph, input: u32, in_low: f32, in_high: f32, in_mid: f32, out_low: f32, out_high: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_levels", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("Levels", dittomesh_core::GraphNodeOp::Levels {
        input: input as usize, in_low, in_mid, in_high, out_low, out_high,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_histogram_scan(
    graph: *mut DmMaterialGraph, input: u32, position: f32, contrast: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_histogram_scan", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("HistScan", dittomesh_core::GraphNodeOp::HistogramScan {
        input: input as usize, position, contrast,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_add_height_to_normal(
    graph: *mut DmMaterialGraph, input: u32, strength: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_graph_add_height_to_normal", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return u32::MAX; }
    let g = unsafe { &mut (*graph).inner };
    g.add_node("HeightToNormal", dittomesh_core::GraphNodeOp::HeightToNormal {
        input: input as usize, strength,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_graph_set_custom_output(
    graph: *mut DmMaterialGraph, name: *const std::ffi::c_char, node_id: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_graph_set_custom_output", FfiFallback::ffi_fallback(), || {
    if graph.is_null() || name.is_null() { return 0; }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else { return 0; };
    let g = unsafe { &mut (*graph).inner };
    g.out_custom.insert(cname.to_string(), node_id as usize);
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_graph_set_outputs(
    graph: *mut DmMaterialGraph,
    base_color: i32, metallic: i32, roughness: i32, height: i32, normal: i32, ao: i32, emissive: i32,
) -> i32 {
    catch_ffi_panic("dm_mat_graph_set_outputs", FfiFallback::ffi_fallback(), || {
    if graph.is_null() { return 0; }
    let g = unsafe { &mut (*graph).inner };
    let opt = |v: i32| if v >= 0 { Some(v as usize) } else { None };
    g.out_base_color = opt(base_color);
    g.out_metallic = opt(metallic);
    g.out_roughness = opt(roughness);
    g.out_height = opt(height);
    g.out_normal = opt(normal);
    g.out_ao = opt(ao);
    g.out_emissive = opt(emissive);
    1
})
}

// ============================================================================
// Photoshop / Substance Painter & Designer Multi-Layer PBR Material Stack & Baker
// ============================================================================

pub struct DmMaterialStack {
    inner: dittomesh_core::MaterialLayerStack,
    cached_brush_stamp: Option<(u64, std::sync::Arc<dittomesh_core::material_layers::BrushMaterialStamp>)>,
    brush_stamp_unpack_count: u64,
    /// The channels last handed out by `dm_mat_stack_channel_ptr`, which gives four numbers per texel.
    channel_views: std::sync::Mutex<std::collections::BTreeMap<u32, dittomesh_core::Tex2D>>,
    /// See `dm_mat_stack_live_preview`.
    preview: Option<(dittomesh_core::material_layers::LivePreview, Box<DmMaterialStack>)>,
    /// The material of the mesh that the layers belong to, if not to the whole of it.
    slot: Option<u32>,
    /// The part of the mesh with that material, as the layers last saw it.
    part: Option<Box<dittomesh_core::SlotPart>>,
    /// Pictures for the next steps, see `dm_mat_stack_stage_step_picture`.
    staged: Vec<std::sync::Arc<dittomesh_core::strokes::StrokePicture>>,
}

impl DmMaterialStack {
    fn holding(inner: dittomesh_core::MaterialLayerStack) -> Self {
        Self {
            inner,
            cached_brush_stamp: None,
            brush_stamp_unpack_count: 0,
            channel_views: std::sync::Mutex::default(),
            preview: None,
            slot: None,
            part: None,
            staged: Vec::new(),
        }
    }

    /// The part of `mesh` that the layers lie on, if they belong to one material.
    fn part_of(&mut self, mesh: &Mesh) -> Option<&mut dittomesh_core::SlotPart> {
        let slot = self.slot?;
        if !self.part.as_ref().is_some_and(|part| part.is_current(mesh, slot)) {
            self.part = Some(Box::new(dittomesh_core::SlotPart::of(mesh, slot)));
        }
        self.part.as_deref_mut()
    }
}

/// What the layers of `stack` lie on: the mesh, or its part with their material.
///
/// # Safety
/// Both pointers are live, and nothing else uses the scene or the part while the surface is in use.
unsafe fn surface_of<'a>(stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64) -> Option<&'a Mesh> {
    let mesh = unsafe { &(*scene).inner }.get(mesh_id)?;
    match unsafe { &mut *stack }.part_of(mesh) {
        Some(part) => Some(&part.mesh),
        None => Some(mesh),
    }
}

/// [`surface_of`] to build its indices and bounds.
///
/// # Safety
/// As for [`surface_of`].
unsafe fn surface_of_mut<'a>(stack: *mut DmMaterialStack, scene: *mut DmScene, mesh_id: u64) -> Option<&'a mut Mesh> {
    let mesh = unsafe { &mut (*scene).inner }.get_mut(mesh_id)?;
    match unsafe { &mut *stack }.part_of(mesh) {
        Some(part) => Some(&mut part.mesh),
        None => Some(mesh),
    }
}

/// The stacks in an array of `count` pointers, without the missing ones.
///
/// # Safety
/// The array holds that many pointers, each null or live and different from the others.
unsafe fn stacks_in<'a>(stacks: *const *mut DmMaterialStack, count: u32) -> Vec<&'a mut DmMaterialStack> {
    if stacks.is_null() {
        return Vec::new();
    }
    unsafe { slice::from_raw_parts(stacks, count as usize) }.iter().filter_map(|&stack| unsafe { stack.as_mut() }).collect()
}

/// The layers of these stacks as they show, with the material that each belongs to.
fn shown<'a>(stacks: &'a mut [&mut DmMaterialStack]) -> Vec<(Option<u32>, &'a dittomesh_core::MaterialLayerStack)> {
    stacks.iter_mut().map(|stack| (stack.slot, blended(&raw const **stack))).collect()
}

/// Makes the layers belong to one material of their mesh: painting, baking and changes of the UVs then only reach the faces
/// that have it. `slot` below zero makes them belong to the whole mesh. Not part of the history or of a saved stack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_material_slot(stack: *mut DmMaterialStack, slot: i32) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_material_slot", 0, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return 0 };
        let slot = u32::try_from(slot).ok();
        if stack.slot != slot {
            (stack.slot, stack.part) = (slot, None);
            if let Some(slot) = slot {
                stack.inner.keep_maps_of_slot(slot);
            }
        }
        1
    })
}

/// The material that the layers belong to, or -1 for the whole mesh.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_material_slot(stack: *const DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_material_slot", -1, || unsafe { stack.as_ref() }.and_then(|stack| stack.slot).map_or(-1, |slot| slot as i32))
}

/// Like `dm_mesh_raycast`, but the ray passes through every material that the layers don't belong to.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_raycast(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max: f32,
) -> DmRayHit {
    catch_ffi_panic("dm_mat_stack_raycast", FfiFallback::ffi_fallback(), || {
        let (Some(stack), Some(scene)) = (unsafe { stack.as_mut() }, unsafe { scene.as_mut() }) else { return ray_hit(None) };
        let Some(mesh) = scene.inner.get_mut(mesh_id) else { return ray_hit(None) };
        let (origin, dir) = ([ox, oy, oz], [dx, dy, dz]);
        ray_hit(match stack.part_of(mesh) {
            Some(part) => part.raycast(origin, dir, t_max),
            None => mesh.raycast(origin, dir, t_max),
        })
    })
}

/// The material that a stroke is for which starts along this ray, or -1 if it meets nothing. That is `chosen` where this
/// material lies in front or close behind, as with a shell around a model, and otherwise the one in front. `chosen` below zero
/// means that none is.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_pick_material_slot(
    scene: *mut DmScene,
    mesh_id: u64,
    ox: f32,
    oy: f32,
    oz: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    t_max: f32,
    chosen: i32,
) -> i32 {
    catch_ffi_panic("dm_mesh_pick_material_slot", -1, || {
        let mesh = unsafe { scene.as_mut() }.and_then(|scene| scene.inner.get_mut(mesh_id));
        let slot = mesh.and_then(|mesh| mesh.pick_material_slot([ox, oy, oz], [dx, dy, dz], t_max, u32::try_from(chosen).ok()));
        slot.map_or(-1, |slot| slot as i32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_mat_stack_create(width: u32, height: u32) -> *mut DmMaterialStack {
    catch_ffi_panic("dm_mat_stack_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmMaterialStack::holding(dittomesh_core::MaterialLayerStack::new(width, height))))
})
}

/// A copy of the layers for another mesh with the same UVs, for the same material, without their undo history. Texels are shared until either
/// is painted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_clone(stack: *const DmMaterialStack) -> *mut DmMaterialStack {
    catch_ffi_panic("dm_mat_stack_clone", std::ptr::null_mut(), || {
        let Some(stack) = (unsafe { stack.as_ref() }) else { return std::ptr::null_mut() };
        let slot = stack.slot;
        Box::into_raw(Box::new(DmMaterialStack { slot, ..DmMaterialStack::holding(stack.inner.clone_without_history()) }))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_destroy(stack: *mut DmMaterialStack) {
    catch_ffi_panic("dm_mat_stack_destroy", FfiFallback::ffi_fallback(), || {
    if !stack.is_null() {
        drop(unsafe { Box::from_raw(stack) });
    }
})
}

/// A stack for reading its blended texture, which is made again first if `dm_mat_stack_rest` freed it.
fn blended<'a>(stack: *const DmMaterialStack) -> &'a dittomesh_core::MaterialLayerStack {
    // SAFETY: callers check for null, and only one thread uses a stack at a time.
    let inner = unsafe { &mut (*stack.cast_mut()).inner };
    if inner.is_resting() {
        inner.evaluate_dirty();
    }
    inner
}

/// Bytes of texels that `stack` holds, with its caches and undo history.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_memory(stack: *const DmMaterialStack) -> u64 {
    catch_ffi_panic("dm_mat_stack_memory", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let stack = unsafe { &*stack };
    let preview = stack.preview.as_ref().map_or(0, |(_, small)| small.inner.memory().total());
    let views = stack.channel_views.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let views: usize = views.values().map(|view| std::mem::size_of_val(view.data.as_slice())).sum();
    (stack.inner.memory().total() + preview + views) as u64
})
}

/// Frees all that can be computed again, for an object that nobody is painting. The next use blends its texture anew.
/// The brush keeps its material. Does nothing to the texture during a stroke.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_rest(stack: *mut DmMaterialStack) {
    catch_ffi_panic("dm_mat_stack_rest", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return; }
    let stack = unsafe { &mut *stack };
    stack.preview = None;
    stack.channel_views.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    stack.inner.rest();
})
}

/// Sets how many bytes the undo history of `stack` may hold on its own. The oldest edits beyond that are forgotten.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_history_budget(stack: *mut DmMaterialStack, bytes: u64) {
    catch_ffi_panic("dm_mat_stack_set_history_budget", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return; }
    unsafe { (*stack).inner.set_history_budget(usize::try_from(bytes).unwrap_or(usize::MAX)) };
})
}

/// A small copy of `stack` for showing edits while they are being made, with no edge longer than `max_edge`. It has what
/// changed since the last call pending, so blend and pack it like any other stack. Leave `stack` itself unblended until
/// the edits pause: what they change stays pending there.
///
/// The copy belongs to `stack`. It is valid until the next call with the same `stack`, and must not be destroyed or edited.
/// Writes its width and height to `out_size` unless that is null.
/// Returns null when `stack` is small enough by itself. A `max_edge` of 0 frees the copy.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_live_preview(stack: *mut DmMaterialStack, max_edge: u32, out_size: *mut u32) -> *mut DmMaterialStack {
    catch_ffi_panic("dm_mat_stack_live_preview", FfiFallback::ffi_fallback(), || {
    if stack.is_null() {
        return std::ptr::null_mut();
    }
    let stack = unsafe { &mut *stack };
    let (mut copies, mut small) = stack.preview.take().unwrap_or_else(|| {
        let small = DmMaterialStack::holding(dittomesh_core::MaterialLayerStack::new(1, 1));
        (Default::default(), Box::new(small))
    });
    if !copies.sync(&mut small.inner, &stack.inner, max_edge) {
        return std::ptr::null_mut();
    }
    if !out_size.is_null() {
        unsafe { std::ptr::copy_nonoverlapping([small.inner.width, small.inner.height].as_ptr(), out_size, 2) };
    }
    let (_, small) = stack.preview.insert((copies, small));
    &mut **small as *mut DmMaterialStack
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_bake_vertex_colors(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_vertex_colors", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    if unsafe { (*stack).inner.bake_vertex_colors_to_layer(mesh, layer_id) } { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_sync_uv_gutter(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_sync_uv_gutter", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    unsafe { (*stack).inner.sync_uv_gutter(mesh) };
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_bake_mesh_maps(
    stack: *mut DmMaterialStack, scene: *mut DmScene, mesh_id: u64, ao_rays: u32, seam_dilation_px: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_mesh_maps", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.sync_uv_gutter(mesh);
    st.bake_own_mesh_maps(mesh, ao_rays, seam_dilation_px);
    1
})
}

/// Bakes the maps that masks and effects read and that the stack does not have yet, from the mesh itself. Those it has stay.
/// Returns how many were baked, or -1.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_bake_missing_mesh_maps(
    stack: *mut DmMaterialStack, scene: *mut DmScene, mesh_id: u64, ao_rays: u32, seam_dilation_px: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_missing_mesh_maps", -1, || {
    if stack.is_null() || scene.is_null() { return -1; }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return -1; };
    let st = unsafe { &mut (*stack).inner };
    st.sync_uv_gutter(mesh);
    st.bake_missing_mesh_maps(mesh, ao_rays, seam_dilation_px) as i32
})
}

/// Bakes the face groups of the mesh for masks that follow them. No other map changes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_bake_face_groups(stack: *mut DmMaterialStack, scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_face_groups", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.sync_uv_gutter(mesh);
    st.bake_face_groups(mesh);
    1
})
}

/// High-Poly -> Low-Poly Mesh Map Baker (Tangent Normal, AO, Curvature, World Normal, Bent Normal,
/// Thickness, Position, Material ID) across 16 cores.
/// Pass `high_mesh_id == 0` or `high_mesh_id == low_mesh_id` to self-bake from `low_mesh_id`.
/// `flip_green` sets the green direction of exported normal maps, as `dm_mat_stack_set_normal_flip_green` does.
/// `cage_extrusion` is in the low-poly mesh's units; zero or less fits the cage to the two meshes.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_bake_from_highpoly(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    low_mesh_id: u64,
    high_mesh_id: u64,
    cage_extrusion: f32,
    ao_rays: u32,
    seam_dilation_px: u32,
    map_mask: u32,
    flip_green: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_from_highpoly", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() {
        return 0;
    }
    let sc = unsafe { &mut (*scene).inner };
    let st = unsafe { &mut (*stack).inner };

    // Prepare low-poly mesh acceleration structures + UV gutter.
    {
        let Some(low) = (unsafe { surface_of_mut(stack, scene, low_mesh_id) }) else {
            return 0;
        };
        low.geom.ensure_adjacency();
        low.geom.recompute_aabb();
        low.ensure_ray_bvh();
        st.sync_uv_gutter(low);
    }

    let use_high = high_mesh_id != 0 && high_mesh_id != low_mesh_id;
    if use_high {
        let Some(high) = sc.get_mut(high_mesh_id) else {
            return 0;
        };
        high.geom.recompute_normals_full();
        high.geom.recompute_aabb();
        high.ensure_ray_bvh();
    }

    let Some(low) = (unsafe { surface_of(stack, scene, low_mesh_id) }) else {
        return 0;
    };
    let high = if use_high { sc.get(high_mesh_id) } else { None };
    let placed = high.and_then(|high| dittomesh_core::mesh_bake::placed_over(low, high));
    let high = placed.as_ref().or(high);

    let mask = if map_mask == 0 {
        dittomesh_core::material_layers::BAKE_MAP_ALL
    } else {
        map_mask
    };
    let maps = st.bake_maps_of(low, high, cage_extrusion, ao_rays.max(1), seam_dilation_px, mask);
    let baked_count = maps.len() as i32;
    if (mask & dittomesh_core::material_layers::BAKE_MAP_TANGENT_NORMAL) != 0 {
        st.normal_flip_green = flip_green != 0;
    }
    st.take_baked_maps(maps, mask & dittomesh_core::material_layers::BAKE_MAP_ALL == dittomesh_core::material_layers::BAKE_MAP_ALL, !use_high);
    baked_count
})
}

/// High-Poly -> Low-Poly baker with match-by-name (`_low` / `_high`) and AO self-occlusion control.
///
/// - `high_mesh_ids` / `high_mesh_count`: high-poly mesh IDs (0 / null for self-bake).
/// - `occluder_mesh_ids` / `occluder_mesh_count`: additional scene mesh IDs that block AO / bent-normal rays when
///   `ao_self_occlusion == 0` (`Always`) without affecting transfer maps (normal, height, curvature, thickness, ID).
/// - `match_mode`: `0` = All, `1` = ByName (`_low` / `_high` sub-part pairing).
/// - `ao_self_occlusion`: `0` = Always, `1` = OnlySameName.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_bake_matched(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    low_mesh_id: u64,
    high_mesh_ids: *const u64,
    high_mesh_count: u32,
    occluder_mesh_ids: *const u64,
    occluder_mesh_count: u32,
    cage_extrusion: f32,
    ao_rays: u32,
    seam_dilation_px: u32,
    map_mask: u32,
    flip_green: u32,
    match_mode: u32,
    ao_self_occlusion: u32,
) -> i32 {
    unsafe {
        dm_mat_stack_bake_matched_with_cage(
            stack,
            scene,
            low_mesh_id,
            high_mesh_ids,
            high_mesh_count,
            occluder_mesh_ids,
            occluder_mesh_count,
            0,
            cage_extrusion,
            ao_rays,
            seam_dilation_px,
            map_mask,
            flip_green,
            match_mode,
            ao_self_occlusion,
        )
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_bake_matched_with_cage(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    low_mesh_id: u64,
    high_mesh_ids: *const u64,
    high_mesh_count: u32,
    occluder_mesh_ids: *const u64,
    occluder_mesh_count: u32,
    cage_mesh_id: u64,
    cage_extrusion: f32,
    ao_rays: u32,
    seam_dilation_px: u32,
    map_mask: u32,
    flip_green: u32,
    match_mode: u32,
    ao_self_occlusion: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_bake_matched_with_cage", FfiFallback::ffi_fallback(), || {
        if stack.is_null() || scene.is_null() {
            return 0;
        }
        let sc = unsafe { &mut (*scene).inner };
        let st = unsafe { &mut (*stack).inner };

        let raw_highs: &[u64] = if high_mesh_ids.is_null() || high_mesh_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(high_mesh_ids, high_mesh_count as usize) }
        };
        let raw_occluders: &[u64] = if occluder_mesh_ids.is_null() || occluder_mesh_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(occluder_mesh_ids, occluder_mesh_count as usize) }
        };

        let cage_id = (cage_mesh_id != 0 && cage_mesh_id != low_mesh_id).then_some(cage_mesh_id);
        let high_ids: Vec<u64> = raw_highs
            .iter()
            .copied()
            .filter(|&id| id != 0 && id != low_mesh_id && Some(id) != cage_id)
            .collect();
        let occ_ids: Vec<u64> = raw_occluders
            .iter()
            .copied()
            .filter(|&id| id != 0 && id != low_mesh_id && Some(id) != cage_id && !high_ids.contains(&id))
            .collect();

        {
            let Some(low) = (unsafe { surface_of_mut(stack, scene, low_mesh_id) }) else {
                return 0;
            };
            low.geom.ensure_adjacency();
            low.geom.recompute_aabb();
            low.ensure_ray_bvh();
            st.sync_uv_gutter(low);
        }

        for &id in high_ids.iter().chain(&occ_ids).chain(cage_id.iter()) {
            if let Some(mesh) = sc.get_mut(id) {
                mesh.geom.recompute_normals_full();
                mesh.geom.recompute_aabb();
                mesh.ensure_ray_bvh();
            }
        }

        let Some(low) = (unsafe { surface_of(stack, scene, low_mesh_id) }) else {
            return 0;
        };
        let highs: Vec<&dittomesh_core::scene::Mesh> = high_ids.iter().filter_map(|&id| sc.get(id)).collect();
        let occluders: Vec<&dittomesh_core::scene::Mesh> = occ_ids.iter().filter_map(|&id| sc.get(id)).collect();
        let cage = cage_id.and_then(|id| sc.get(id));

        let mask = if map_mask == 0 { dittomesh_core::material_layers::BAKE_MAP_ALL } else { map_mask };
        let settings = dittomesh_core::mesh_bake::MatchedBakeSettings {
            cage_extrusion,
            ao_rays: ao_rays.max(1),
            seam_dilation_px,
            map_mask: mask,
            flip_green: false,
            match_mode: dittomesh_core::mesh_bake::BakeMatchMode::from_u32(match_mode),
            ao_occlusion: dittomesh_core::mesh_bake::BakeAoOcclusion::from_u32(ao_self_occlusion),
        };
        let maps = st.bake_maps_matched_with_cage(low, &highs, &occluders, cage, &settings);
        let baked_count = maps.len() as i32;
        if (mask & dittomesh_core::material_layers::BAKE_MAP_TANGENT_NORMAL) != 0 {
            st.normal_flip_green = flip_green != 0;
        }
        st.take_baked_maps(
            maps,
            mask & dittomesh_core::material_layers::BAKE_MAP_ALL == dittomesh_core::material_layers::BAKE_MAP_ALL,
            highs.is_empty(),
        );
        baked_count
    })
}

/// Chooses the green direction of exported normal maps: `0` = OpenGL (+Y), anything else = DirectX (-Y).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_normal_flip_green(stack: *mut DmMaterialStack, flip_green: u32) {
    catch_ffi_panic("dm_mat_stack_set_normal_flip_green", FfiFallback::ffi_fallback(), || {
    if !stack.is_null() {
        unsafe { (*stack).inner.normal_flip_green = flip_green != 0; }
    }
})
}

/// The distance in mesh units that white stands for in the baked height map, or `0` when there is no such map.
/// Mid grey is the low-poly surface. The map itself is channel 7 of `dm_mat_stack_export_png` and of the UDIM tiles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_baked_height_range(stack: *const DmMaterialStack) -> f32 {
    catch_ffi_panic("dm_mat_stack_baked_height_range", FfiFallback::ffi_fallback(), || {
    if stack.is_null() {
        return 0.0;
    }
    let map = unsafe { (*stack).inner.mesh_maps.get(&dittomesh_core::MeshMapKind::Height) };
    map.map_or(0.0, |map| map.texel(0)[3])
})
}

/// How many times brighter the glow is than its exported pictures, from 1 on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_glow_strength(stack: *const DmMaterialStack) -> f32 {
    catch_ffi_panic("dm_mat_stack_glow_strength", FfiFallback::ffi_fallback(), || {
        if stack.is_null() { 1.0 } else { blended(stack).glow_strength() }
    })
}

/// Returns `1` if the stack currently holds a baked map for `map_bit` (`0=TangentNormal, 1=AO, 2=Curvature, 3=WorldNormal, 4=BentNormal, 5=Thickness, 6=Position, 7=IdMap, 8=Height`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_has_baked_map(stack: *const DmMaterialStack, map_index: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_has_baked_map", FfiFallback::ffi_fallback(), || {
    if stack.is_null() {
        return 0;
    }
    let kind = match map_index {
        0 => dittomesh_core::MeshMapKind::TangentNormal,
        1 => dittomesh_core::MeshMapKind::AmbientOcclusion,
        2 => dittomesh_core::MeshMapKind::Curvature,
        3 => dittomesh_core::MeshMapKind::WorldNormal,
        4 => dittomesh_core::MeshMapKind::BentNormal,
        5 => dittomesh_core::MeshMapKind::Thickness,
        6 => dittomesh_core::MeshMapKind::Position,
        7 => dittomesh_core::MeshMapKind::IdMap,
        8 => dittomesh_core::MeshMapKind::Height,
        _ => return 0,
    };
    let st = unsafe { &(*stack).inner };
    i32::from(st.mesh_maps.contains_key(&kind))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_fill_layer(
    stack: *mut DmMaterialStack, r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_add_fill_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let idx = st.layers.len();
    st.add_fill_layer(format!("Fill {idx}"), [r, g, b, a], metallic, roughness, height)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_fill_values(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    metallic: f32,
    roughness: f32,
    height: f32,
    em_r: f32,
    em_g: f32,
    em_b: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_fill_values", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    if st.set_fill_values(layer_id, [r, g, b, a], metallic, roughness, height, [em_r, em_g, em_b]) { 1 } else { 0 }
})
}

/// Copies packed ARGB buffers of `tex_w * tex_h` texels.
unsafe fn packed_maps_from_argb_ptrs(
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> Option<dittomesh_core::PackedPbrMaps> {
    if tex_w == 0 || tex_h == 0 || base_argb.is_null() {
        return None;
    }
    let count = (tex_w as usize).checked_mul(tex_h as usize)?;
    // SAFETY: the caller gives `count` texels behind every pointer that isn't null.
    let map = |ptr: *const i32| (!ptr.is_null()).then(|| unsafe { slice::from_raw_parts(ptr, count) });
    dittomesh_core::PackedPbrMaps::new(tex_w, tex_h, map(base_argb)?, map(aorm_argb), map(emissive_argb))
}

/// Fast FNV-1a content fingerprint over ARGB material stamp buffers (< 100 ns).
/// Hashes dimensions, null flags, and up to 64 evenly-spaced texels across each non-null buffer.
unsafe fn fingerprint_argb_maps(
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    let flags: u64 = u64::from(!base_argb.is_null())
        | (u64::from(!aorm_argb.is_null()) << 1)
        | (u64::from(!emissive_argb.is_null()) << 2);
    mix(&mut h, ((tex_w as u64) << 32) | (tex_h as u64));
    mix(&mut h, flags);
    let Some(count) = (tex_w as usize).checked_mul(tex_h as usize) else {
        return h;
    };
    if count == 0 {
        return h;
    }
    let samples = count.min(64);
    let mut hash_buf = |ptr: *const i32| {
        if ptr.is_null() {
            return;
        }
        let s = unsafe { slice::from_raw_parts(ptr, count) };
        if samples == count {
            for &px in s {
                mix(&mut h, px as u32 as u64);
            }
        } else {
            let max_i = (count - 1) as u64;
            let denom = (samples - 1) as u64;
            for k in 0..samples {
                let idx = ((k as u64 * max_i) / denom) as usize;
                mix(&mut h, s[idx] as u32 as u64);
            }
        }
    };
    hash_buf(base_argb);
    hash_buf(aorm_argb);
    hash_buf(emissive_argb);
    h
}

/// Sentinel `tex_w` value for `dm_mat_stack_paint_3d_material_ribbon` / `_dab` instructing the kernel
/// to reuse the `BrushMaterialStamp` previously uploaded via `dm_mat_stack_set_brush_material_maps`
/// with zero per-dab allocation, copy, or fingerprinting (critical for WASM/Browser & Native drag speed!).
pub const DM_USE_CACHED_BRUSH_STAMP: u32 = u32::MAX;

/// Returns a cached interleaved `BrushMaterialStamp` when `tex_w == DM_USE_CACHED_BRUSH_STAMP` (zero copy/hash)
/// or when the ARGB maps match the last unpacked material on `stack`, otherwise unpacks and caches it once.
unsafe fn cached_brush_stamp_from_argb_ptrs(
    stack: &mut DmMaterialStack,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> Option<std::sync::Arc<dittomesh_core::material_layers::BrushMaterialStamp>> {
    if tex_w == DM_USE_CACHED_BRUSH_STAMP {
        return stack.cached_brush_stamp.as_ref().map(|(_, stamp)| std::sync::Arc::clone(stamp));
    }
    if tex_w == 0 || tex_h == 0 || base_argb.is_null() {
        return None;
    }
    let fp = unsafe { fingerprint_argb_maps(tex_w, tex_h, base_argb, aorm_argb, emissive_argb) };
    if let Some((cached_fp, ref stamp)) = stack.cached_brush_stamp {
        if cached_fp == fp {
            return Some(std::sync::Arc::clone(stamp));
        }
    }
    let set = unsafe { packed_maps_from_argb_ptrs(tex_w, tex_h, base_argb, aorm_argb, emissive_argb) }?.to_pbr();
    let stamp = std::sync::Arc::new(dittomesh_core::material_layers::BrushMaterialStamp::from_pbr(set));
    stack.cached_brush_stamp = Some((fp, std::sync::Arc::clone(&stamp)));
    stack.brush_stamp_unpack_count += 1;
    Some(stamp)
}

/// Uploads and caches the active 3D brush material maps (`base_argb`, `aorm_argb`, `emissive_argb`) ONCE
/// on `stack` so subsequent `dm_mat_stack_paint_3d_material_ribbon` calls can pass `tex_w = 0xFFFFFFFF`
/// (`DM_USE_CACHED_BRUSH_STAMP`) with zero per-dab allocation or copy. Pass `tex_w = 0` or null `base_argb` to clear.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_material_maps(
    stack: *mut DmMaterialStack,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_material_maps", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let st = unsafe { &mut *stack };
        // The fingerprint looks at some texels only, and a new material may differ in the others.
        st.cached_brush_stamp = None;
        if tex_w == 0 || tex_h == 0 || base_argb.is_null() {
            return 1;
        }
        if unsafe { cached_brush_stamp_from_argb_ptrs(st, tex_w, tex_h, base_argb, aorm_argb, emissive_argb) }.is_some() {
            1
        } else {
            0
        }
    })
}

/// Packs two edges for a `Fill` layer with maps: those of its maps in the low 32 bits, and those that would
/// match the detail of the texture set in the high 32 bits. 0 for any other layer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_fill_map_detail(stack: *mut DmMaterialStack, layer_id: u32) -> u64 {
    catch_ffi_panic("dm_mat_stack_fill_map_detail", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let st = unsafe { &mut (*stack).inner };
        st.fill_map_detail(layer_id).map_or(0, |(edge, wanted)| u64::from(wanted) << 32 | u64::from(edge))
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_fill_pbr_maps(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_fill_pbr_maps", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let set = match unsafe { packed_maps_from_argb_ptrs(tex_w, tex_h, base_argb, aorm_argb, emissive_argb) } {
        Some(maps) => st.set_fill_packed_maps(layer_id, maps),
        None => st.set_fill_pbr_maps(layer_id, None),
    };
    i32::from(set)
})
}

/// Gives the picture or material at place `effect` among a layer's mask effects its texels. The maps are as in
/// `dm_mat_stack_set_fill_pbr_maps`, with the opacity of a picture in the top byte of `base_argb`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_mask_maps(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    effect: u32,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_mask_maps", 0, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return 0 };
        let Some(maps) = (unsafe { packed_maps_from_argb_ptrs(tex_w, tex_h, base_argb, aorm_argb, emissive_argb) }) else { return 0 };
        i32::from(stack.inner.set_mask_maps(layer_id, effect as usize, maps))
    })
}

/// Like `dm_mat_stack_fill_map_detail`, for the picture or material at place `effect` among a layer's mask effects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_mask_map_detail(stack: *mut DmMaterialStack, layer_id: u32, effect: u32) -> u64 {
    catch_ffi_panic("dm_mat_stack_mask_map_detail", 0, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return 0 };
        let detail = stack.inner.mask_map_detail(layer_id, effect as usize);
        detail.map_or(0, |(edge, wanted)| u64::from(wanted) << 32 | u64::from(edge))
    })
}

/// Notes what a Fill layer that was just added shows on the faces of material `slot`, for a mesh with
/// several materials. The maps are as in `dm_mat_stack_set_fill_pbr_maps`; `normal_argb` holds tangent
/// normals with green along V. Every pointer but `base_argb` may be null. The notes hold until the next
/// step of the history: `dm_mat_stack_join_slot_maps` or a remesh makes one set of maps of them.
/// Returns 1 when noted.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_slot_maps(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    slot: u32,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
    normal_argb: *const i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_slot_maps", 0, || {
        let Some(stack) = (unsafe { stack.as_mut() }) else { return 0 };
        let Some(mut maps) = (unsafe { packed_maps_from_argb_ptrs(tex_w, tex_h, base_argb, aorm_argb, emissive_argb) }) else { return 0 };
        if !normal_argb.is_null() {
            // SAFETY: the caller gives as many texels as behind `base_argb`.
            let normal = unsafe { slice::from_raw_parts(normal_argb, tex_w as usize * tex_h as usize) };
            let Some(bumpy) = maps.with_normals(normal) else { return 0 };
            maps = bumpy;
        }
        stack.inner.set_slot_maps(layer_id, slot, maps);
        1
    })
}

/// Makes one set of maps of those that `dm_mat_stack_set_slot_maps` noted, if every material of the mesh
/// has its own place in the UV square. Returns 1 when the layer shows the right material everywhere, and
/// 0 when materials share texels: a remesh with this stack still gives each its own maps, but until
/// then the layers show one material in place of the others.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_join_slot_maps(stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mat_stack_join_slot_maps", 0, || {
        let (Some(stack), Some(scene)) = (unsafe { stack.as_mut() }, unsafe { scene.as_ref() }) else { return 0 };
        let Some(mesh) = scene.inner.get(mesh_id) else { return 0 };
        i32::from(stack.inner.join_slot_maps(mesh))
    })
}

/// Returns 1 while the layers show one material in place of others: see `dm_mat_stack_join_slot_maps`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_has_slot_maps(stack: *const DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_has_slot_maps", 0, || {
        let Some(stack) = (unsafe { stack.as_ref() }) else { return 0 };
        i32::from(stack.inner.has_slot_maps())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_material_dab(
    stack: *mut DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    layer_id: u32,
    cx: f32,
    cy: f32,
    cz: f32,
    channel_mask: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    metallic: f32,
    roughness: f32,
    height: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
    symmetry: u32,
    sym_ox: f32,
    sym_oy: f32,
    sym_oz: f32,
    radial_count: u32,
    radial_axis: u32,
    eraser: u32,
    tiling: f32,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_material_dab", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let stamp = unsafe {
        cached_brush_stamp_from_argb_ptrs(&mut *stack, tex_w, tex_h, base_argb, aorm_argb, emissive_argb)
    };
    let st = unsafe { &mut (*stack).inner };
    st.paint_3d_material_dab(
        mesh,
        layer_id,
        [cx, cy, cz],
        dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask(channel_mask),
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            radius,
            strength,
            falloff: falloff_from_u32(falloff),
            symmetry: SymmetryFlags(symmetry),
            ..Default::default()
        },
        stamp.as_ref().map(|s| s.source.as_ref()),
        tiling,
        [sym_ox, sym_oy, sym_oz],
        radial_count,
        radial_axis,
        eraser != 0,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_paint_layer(stack: *mut DmMaterialStack) -> u32 {
    catch_ffi_panic("dm_mat_stack_add_paint_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let idx = st.layers.len();
    st.add_paint_layer(format!("Paint {idx}"))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_procedural_layer_from_graph(
    stack: *mut DmMaterialStack, graph: *const DmMaterialGraph,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_add_procedural_layer_from_graph", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || graph.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let g = unsafe { (*graph).inner.clone() };
    let idx = st.layers.len();
    st.add_procedural_layer(format!("Graph {idx}"), g)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_props(
    stack: *mut DmMaterialStack, layer_id: u32, visible: u32, opacity: f32, blend_mode: u32, channel_mask: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_props", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let blend_mode = dittomesh_core::LayerBlendMode::from_u32(blend_mode);
    i32::from(st.set_layer_props(layer_id, visible != 0, opacity, blend_mode, dittomesh_core::PbrChannelMask(channel_mask)))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_projection(
    stack: *mut DmMaterialStack, layer_id: u32, proj_mode: u32, tiling: f32, triplanar_hardness: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_projection", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let Some(layer) = st.get_layer_mut(layer_id) else { return 0; };
    layer.projection = dittomesh_core::ProjectionMode::from_u32(proj_mode);
    layer.projection_tiling = tiling.max(1e-3);
    layer.triplanar_hardness = triplanar_hardness.max(0.5);
    st.invalidate_layer_caches();
    st.mark_full_dirty();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_channel_override(
    stack: *mut DmMaterialStack, layer_id: u32, channel_id: u32, enabled: u32, blend_mode: u32, opacity: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_channel_override", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let Some(layer) = st.get_layer_mut(layer_id) else { return 0; };
    let val = if enabled != 0 {
        Some((dittomesh_core::LayerBlendMode::from_u32(blend_mode), opacity.clamp(0.0, 1.0)))
    } else {
        None
    };
    match channel_id {
        0 => layer.channel_overrides.base_color = val,
        1 => layer.channel_overrides.metallic = val,
        2 => layer.channel_overrides.roughness = val,
        3 => layer.channel_overrides.height = val,
        4 => layer.channel_overrides.normal = val,
        5 => layer.channel_overrides.ao = val,
        6 => layer.channel_overrides.emissive = val,
        _ => return 0,
    }
    st.mark_layer_dirty(layer_id);
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_curvature(
    stack: *mut DmMaterialStack, layer_id: u32,
    balance: f32, contrast: f32, invert: u32,
    grunge_amount: f32, grunge_scale: f32, seed: u32,
    blend_mode: u32, opacity: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_curvature", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::CurvatureGenerator {
            balance, contrast, invert: invert != 0, grunge_amount, grunge_scale, seed,
        },
        dittomesh_core::LayerBlendMode::from_u32(blend_mode),
        opacity,
    )))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_ao(
    stack: *mut DmMaterialStack, layer_id: u32,
    balance: f32, contrast: f32, invert: u32,
    grunge_amount: f32, grunge_scale: f32, seed: u32,
    blend_mode: u32, opacity: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_ao", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::AoGenerator {
            balance, contrast, invert: invert != 0, grunge_amount, grunge_scale, seed,
        },
        dittomesh_core::LayerBlendMode::from_u32(blend_mode),
        opacity,
    )))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_dab(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    cx: f32, cy: f32, cz: f32, channel_mask: u32,
    r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32,
    radius: f32, strength: f32, falloff: u32, symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_dab", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.paint_3d_dab(
        mesh,
        layer_id,
        [cx, cy, cz],
        dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask(channel_mask),
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            radius,
            strength,
            falloff: falloff_from_u32(falloff),
            symmetry: SymmetryFlags(symmetry),
            ..Default::default()
        },
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_dab_ex(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    cx: f32, cy: f32, cz: f32, channel_mask: u32,
    r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32,
    radius: f32, strength: f32, falloff: u32, symmetry: u32,
    tool: u32, clone_du: f32, clone_dv: f32, record_undo: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_dab_ex", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let t = match tool {
        1 => dittomesh_core::PainterTool::Eraser,
        2 => dittomesh_core::PainterTool::Smudge,
        3 => dittomesh_core::PainterTool::Clone,
        _ => dittomesh_core::PainterTool::Brush,
    };
    st.paint_3d_dab_ex(
        mesh,
        layer_id,
        [cx, cy, cz],
        dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask(channel_mask),
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            radius,
            strength,
            falloff: falloff_from_u32(falloff),
            symmetry: SymmetryFlags(symmetry),
            ..Default::default()
        },
        t,
        None,
        [clone_du, clone_dv],
        record_undo != 0,
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_polygon_fill_3d(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    seed_tri: u32, fill_mode: u32, fill_mask: u32, channel_mask: u32,
    r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32, mask_value: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_polygon_fill_3d", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let Some(seed_tri) = (match unsafe { &(*stack).part } {
        Some(part) if unsafe { (*stack).slot }.is_some() => part.triangle(seed_tri),
        _ => Some(seed_tri),
    }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let mode = match fill_mode {
        0 => dittomesh_core::PolygonFillMode::Triangle,
        1 => dittomesh_core::PolygonFillMode::Face,
        2 => dittomesh_core::PolygonFillMode::UvIsland,
        4 => dittomesh_core::PolygonFillMode::FaceGroup,
        _ => dittomesh_core::PolygonFillMode::ConnectedMesh,
    };
    st.polygon_fill_3d(
        mesh,
        layer_id,
        seed_tri as usize,
        mode,
        fill_mask != 0,
        dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask(channel_mask),
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            ..Default::default()
        },
        mask_value,
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_particle_brush(
    stack: *mut DmMaterialStack, scene: *mut DmScene, mesh_id: u64, layer_id: u32,
    ex: f32, ey: f32, ez: f32, kind: u32, particle_count: u32, steps: u32,
    gx: f32, gy: f32, gz: f32,
    r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32,
    radius: f32, strength: f32, seed: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_particle_brush", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let pk = match kind {
        1 => dittomesh_core::ParticleBrushKind::Leaks,
        2 => dittomesh_core::ParticleBrushKind::DustSettle,
        3 => dittomesh_core::ParticleBrushKind::FractureSparks,
        _ => dittomesh_core::ParticleBrushKind::RainDrips,
    };
    st.paint_particle_brush(
        mesh,
        layer_id,
        [ex, ey, ez],
        pk,
        particle_count,
        steps,
        [gx, gy, gz],
        dittomesh_core::MultiChannelBrush {
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            radius,
            strength,
            ..Default::default()
        },
        seed,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_begin_paint_stroke(
    stack: *mut DmMaterialStack,
    layer_id: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_begin_paint_stroke", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    if unsafe { (*stack).inner.begin_paint_stroke(layer_id) } { 1 } else { 0 }
})
}

/// Takes back the open stroke. The undo and redo history stay as they were.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_cancel_paint_stroke(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_cancel_paint_stroke", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    if unsafe { (*stack).inner.cancel_paint_stroke() } { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_end_paint_stroke(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_end_paint_stroke", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    if unsafe { (*stack).inner.end_paint_stroke() } { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_pack_dirty_pbr(
    stack: *mut DmMaterialStack,
    out_base_argb: *mut u32,
    out_aorm_argb: *mut u32,
    out_normal_argb: *mut u32,
    out_emissive_argb: *mut u32,
    pixel_cap: u32,
    full_repack: u32,
    out_rect4: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_pack_dirty_pbr", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_base_argb.is_null() || out_aorm_argb.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let cap = pixel_cap as usize;
    let base_slice = unsafe { std::slice::from_raw_parts_mut(out_base_argb, cap) };
    let aorm_slice = unsafe { std::slice::from_raw_parts_mut(out_aorm_argb, cap) };
    let normal_slice = if out_normal_argb.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_normal_argb, cap) })
    };
    let emissive_slice = if out_emissive_argb.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_emissive_argb, cap) })
    };
    let rect = st.pack_dirty_pbr_argb_flipped(base_slice, aorm_slice, normal_slice, emissive_slice, full_repack != 0);
    if !out_rect4.is_null() {
        unsafe { std::ptr::copy_nonoverlapping(rect.as_ptr(), out_rect4, 4); }
    }
    if rect[2] > 0 && rect[3] > 0 { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_dirty_base_aorm(
    stack: *mut DmMaterialStack,
    out_base_argb: *mut u32,
    out_aorm_argb: *mut u32,
    pixel_cap: u32,
    full_repack: u32,
    out_rect4: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_pack_dirty_base_aorm", FfiFallback::ffi_fallback(), || {
    unsafe {
        dm_mat_stack_pack_dirty_pbr(
            stack,
            out_base_argb,
            out_aorm_argb,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            pixel_cap,
            full_repack,
            out_rect4,
        )
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_push_undo_snapshot(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_push_undo_snapshot", FfiFallback::ffi_fallback(), || {
    if stack.is_null() {
        return 0;
    }
    unsafe { (*stack).inner.push_structural_undo_snapshot() };
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_undo(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_undo", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    if unsafe { (*stack).inner.undo() } { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_redo(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_redo", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    if unsafe { (*stack).inner.redo() } { 1 } else { 0 }
})
}

/// Starts an edit of the layers that ends with [`dm_mat_stack_end_edit`] and is one step of the history.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_begin_edit(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_begin_edit", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let stack = unsafe { &mut (*stack).inner };
        stack.begin_edit();
        1
    })
}

/// Ends an edit. Returns `1` if it left a step: when it changed the material, or with `always`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_end_edit(stack: *mut DmMaterialStack, always: i32) -> i32 {
    catch_ffi_panic("dm_mat_stack_end_edit", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let stack = unsafe { &mut (*stack).inner };
        i32::from(stack.end_edit(always != 0))
    })
}

/// How many steps of history lie behind the layers, counting those forgotten for memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_history_position(stack: *mut DmMaterialStack) -> u64 {
    catch_ffi_panic("dm_mat_stack_history_position", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let stack = unsafe { &mut (*stack).inner };
        stack.history_position()
    })
}

/// Undoes or redoes up to a position. Returns `0`, with nothing changed, if the history no longer reaches it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_seek_history(stack: *mut DmMaterialStack, position: u64) -> i32 {
    catch_ffi_panic("dm_mat_stack_seek_history", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        let stack = unsafe { &mut (*stack).inner };
        i32::from(stack.seek_history(position))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_color_format(
    stack: *mut DmMaterialStack, color_depth: u32, color_space: u32, hdr_unclamped: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_color_format", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.color_depth = dittomesh_core::ColorDepth::from_u32(color_depth);
    st.color_space = dittomesh_core::ColorSpace::from_u32(color_space);
    st.hdr_unclamped = hdr_unclamped != 0;
    st.invalidate_layer_caches();
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_register_custom_channel(
    stack: *mut DmMaterialStack, name: *const std::ffi::c_char,
    r: f32, g: f32, b: f32, a: f32,
    color_depth: u32, color_space: u32, hdr_unclamped: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_register_custom_channel", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || name.is_null() { return 0; }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.register_custom_channel(
        cname,
        [r, g, b, a],
        dittomesh_core::ColorDepth::from_u32(color_depth),
        dittomesh_core::ColorSpace::from_u32(color_space),
        hdr_unclamped != 0,
    );
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_fill_custom_channel(
    stack: *mut DmMaterialStack, layer_id: u32, name: *const std::ffi::c_char,
    r: f32, g: f32, b: f32, a: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_fill_custom_channel", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || name.is_null() { return 0; }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else { return 0; };
    if unsafe { (*stack).inner.set_fill_custom_channel(layer_id, cname, [r, g, b, a]) } { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_custom_3d_dab(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    name: *const std::ffi::c_char,
    cx: f32, cy: f32, cz: f32, r: f32, g: f32, b: f32, a: f32,
    radius: f32, strength: f32, falloff: u32, symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_custom_3d_dab", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() || name.is_null() { return 0; }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else { return 0; };
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.paint_custom_3d_dab(
        mesh, layer_id, cname, [cx, cy, cz], [r, g, b, a], radius, strength,
        falloff_from_u32(falloff), SymmetryFlags(symmetry),
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_custom_channel_ptr(
    stack: *const DmMaterialStack, name: *const std::ffi::c_char,
    out_width: *mut u32, out_height: *mut u32,
) -> *const f32 {
    catch_ffi_panic("dm_mat_stack_custom_channel_ptr", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || name.is_null() { return std::ptr::null(); }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else { return std::ptr::null(); };
    let st = blended(stack);
    let Some(tex) = st.composite.custom.get(cname) else { return std::ptr::null(); };
    if !out_width.is_null() { unsafe { *out_width = tex.width; } }
    if !out_height.is_null() { unsafe { *out_height = tex.height; } }
    tex.data.as_ptr() as *const f32
})
}

fn resolve_stack_tex<'a>(
    st: &'a dittomesh_core::MaterialLayerStack,
    channel_id: u32,
    custom_name: *const std::ffi::c_char,
) -> Option<std::borrow::Cow<'a, dittomesh_core::Tex2D>> {
    if !custom_name.is_null() {
        let cname = (unsafe { std::ffi::CStr::from_ptr(custom_name) }).to_str().ok()?;
        return st.composite.custom.get(cname).map(std::borrow::Cow::Borrowed);
    }
    st.composite.channel(channel_id)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_channel_u16(
    stack: *const DmMaterialStack, channel_id: u32, custom_name_or_null: *const std::ffi::c_char,
    srgb: u32, out_u16: *mut u16, out_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_pack_channel_u16", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_u16.is_null() { return 0; }
    let st = blended(stack);
    let Some(tex) = resolve_stack_tex(st, channel_id, custom_name_or_null) else { return 0; };
    let packed = tex.pack_rgba16_unorm(srgb != 0);
    let n = packed.len().min(out_cap as usize);
    unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), out_u16, n); }
    n as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_channel_f16(
    stack: *const DmMaterialStack, channel_id: u32, custom_name_or_null: *const std::ffi::c_char,
    out_u16: *mut u16, out_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_pack_channel_f16", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_u16.is_null() { return 0; }
    let st = blended(stack);
    let Some(tex) = resolve_stack_tex(st, channel_id, custom_name_or_null) else { return 0; };
    let packed = tex.pack_rgba16f();
    let n = packed.len().min(out_cap as usize);
    unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), out_u16, n); }
    n as u32
})
}

// ============================================================================
// First-Class Boolean Split, Planar Cuts/Splits & Infinite-Line / Ray Ops
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmLineHit {
    pub t: f32,
    pub pos_x: f32,
    pub pos_y: f32,
    pub pos_z: f32,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub tri_index: u32,
    pub entering: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmLineClosest {
    pub hit: u32,
    pub distance: f32,
    pub line_t: f32,
    pub line_x: f32,
    pub line_y: f32,
    pub line_z: f32,
    pub mesh_x: f32,
    pub mesh_y: f32,
    pub mesh_z: f32,
    pub tri_index: u32,
    pub nearest_vertex: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_boolean_split(
    scene: *mut DmScene, mesh_a: u64, mesh_b: u64,
    out_outer_id: *mut u64, out_inner_id: *mut u64,
) -> i32 {
    catch_ffi_panic("dm_boolean_split", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_outer_id.is_null() || out_inner_id.is_null() { return 0; }
    let sc = unsafe { &mut (*scene).inner };
    let (Some(a), Some(b)) = (sc.get(mesh_a), sc.get(mesh_b)) else { return 0; };
    let (outer, inner) = a.boolean_split_by(b);
    let oid = sc.add_mesh(outer);
    let iid = sc.add_mesh(inner);
    unsafe { *out_outer_id = oid; *out_inner_id = iid; }
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_planar_cut(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, nx: f32, ny: f32, nz: f32,
    keep_positive: u32, cap_holes: u32,
) -> EditResult {
    catch_ffi_panic("dm_planar_cut", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.planar_cut([ox, oy, oz], [nx, ny, nz], keep_positive != 0, cap_holes != 0)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_planar_split(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, nx: f32, ny: f32, nz: f32, cap_holes: u32,
    out_pos_id: *mut u64, out_neg_id: *mut u64,
) -> i32 {
    catch_ffi_panic("dm_planar_split", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_pos_id.is_null() || out_neg_id.is_null() { return 0; }
    let sc = unsafe { &mut (*scene).inner };
    let Some(mesh) = sc.get(mesh_id) else { return 0; };
    let (pm, nm) = mesh.planar_split([ox, oy, oz], [nx, ny, nz], cap_holes != 0);
    let pid = sc.add_mesh(pm);
    let nid = sc.add_mesh(nm);
    unsafe { *out_pos_id = pid; *out_neg_id = nid; }
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_line_planar_split(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32,
    vx: f32, vy: f32, vz: f32, cap_holes: u32,
    out_pos_id: *mut u64, out_neg_id: *mut u64,
) -> i32 {
    catch_ffi_panic("dm_line_planar_split", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_pos_id.is_null() || out_neg_id.is_null() { return 0; }
    let sc = unsafe { &mut (*scene).inner };
    let Some(mesh) = sc.get(mesh_id) else { return 0; };
    let line = dittomesh_core::InfiniteLine::new([ox, oy, oz], [dx, dy, dz]);
    let (pm, nm) = mesh.line_planar_split(line, [vx, vy, vz], cap_holes != 0);
    let pid = sc.add_mesh(pm);
    let nid = sc.add_mesh(nm);
    unsafe { *out_pos_id = pid; *out_neg_id = nid; }
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_line_drill_hole(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, radius: f32, segments: u32,
) -> EditResult {
    catch_ffi_panic("dm_line_drill_hole", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    let line = dittomesh_core::InfiniteLine::new([ox, oy, oz], [dx, dy, dz]);
    mesh.line_drill_hole(line, radius, segments)
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_raycast_all_hits(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32, t_max: f32,
    out_hits: *mut DmLineHit, max_hits: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_raycast_all_hits", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_hits.is_null() || max_hits == 0 { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let hits = mesh.raycast_all_hits([ox, oy, oz], [dx, dy, dz], t_max);
    let n = hits.len().min(max_hits as usize);
    for (i, h) in hits.iter().take(n).enumerate() {
        unsafe {
            *out_hits.add(i) = DmLineHit {
                t: h.t, pos_x: h.position[0], pos_y: h.position[1], pos_z: h.position[2],
                nx: h.normal[0], ny: h.normal[1], nz: h.normal[2],
                tri_index: h.tri_index, entering: h.entering as u32,
            };
        }
    }
    n as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_infinite_line_intersect(
    scene: *mut DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32,
    out_hits: *mut DmLineHit, max_hits: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_infinite_line_intersect", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_hits.is_null() || max_hits == 0 { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let line = dittomesh_core::InfiniteLine::new([ox, oy, oz], [dx, dy, dz]);
    let hits = mesh.infinite_line_intersect(line);
    let n = hits.len().min(max_hits as usize);
    for (i, h) in hits.iter().take(n).enumerate() {
        unsafe {
            *out_hits.add(i) = DmLineHit {
                t: h.t, pos_x: h.position[0], pos_y: h.position[1], pos_z: h.position[2],
                nx: h.normal[0], ny: h.normal[1], nz: h.normal[2],
                tri_index: h.tri_index, entering: h.entering as u32,
            };
        }
    }
    n as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_closest_point_to_line(
    scene: *const DmScene, mesh_id: u64,
    ox: f32, oy: f32, oz: f32, dx: f32, dy: f32, dz: f32,
) -> DmLineClosest {
    catch_ffi_panic("dm_mesh_closest_point_to_line", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DmLineClosest::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return DmLineClosest::default(); };
    let line = dittomesh_core::InfiniteLine::new([ox, oy, oz], [dx, dy, dz]);
    let Some(r) = mesh.closest_point_to_line(line) else { return DmLineClosest::default(); };
    DmLineClosest {
        hit: 1,
        distance: r.distance,
        line_t: r.line_t,
        line_x: r.point_on_line[0], line_y: r.point_on_line[1], line_z: r.point_on_line[2],
        mesh_x: r.point_on_mesh[0], mesh_y: r.point_on_mesh[1], mesh_z: r.point_on_mesh[2],
        tri_index: r.tri_index,
        nearest_vertex: r.nearest_vertex,
    }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_mask_3d_dab(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    cx: f32, cy: f32, cz: f32, target_value: f32,
    radius: f32, strength: f32, falloff: u32, symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_mask_3d_dab", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.paint_mask_3d_dab(mesh, layer_id, [cx, cy, cz], target_value, radius, strength, falloff_from_u32(falloff), SymmetryFlags(symmetry))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_evaluate_dirty(stack: *mut DmMaterialStack) -> i32 {
    catch_ffi_panic("dm_mat_stack_evaluate_dirty", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    unsafe { (*stack).inner.evaluate_dirty() };
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_channel_ptr(
    stack: *const DmMaterialStack, channel_id: u32, out_width: *mut u32, out_height: *mut u32,
) -> *const f32 {
    catch_ffi_panic("dm_mat_stack_channel_ptr", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return std::ptr::null(); }
    let st = blended(stack);
    if !out_width.is_null() { unsafe { *out_width = st.composite.base_color.width; } }
    if !out_height.is_null() { unsafe { *out_height = st.composite.base_color.height; } }
    if channel_id == 0 {
        return st.composite.base_color.data.as_ptr() as *const f32;
    }
    let Some(tex) = st.composite.channel(channel_id) else { return std::ptr::null(); };
    let mut views = unsafe { &(*stack).channel_views }.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let tex = views.entry(channel_id).insert_entry(tex.into_owned()).into_mut();
    tex.data.as_ptr() as *const f32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_compute_heat_weights(
    skel: *const DmSkeleton, scene: *mut DmScene, mesh_id: u64, diffusion_strength: u32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_compute_heat_weights", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let ok = unsafe { (*skel).inner.compute_heat_weights(&mut mesh.geom, &mut mesh.attrs, diffusion_strength) };
    mesh.invalidate_weight_preview();
    if ok { mesh.skin.capture_rest_pose(&mesh.geom); 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_box_projection(
    stack: *mut DmMaterialStack, scene: *const DmScene, mesh_id: u64, layer_id: u32,
    ox: f32, oy: f32, oz: f32,
    rx: f32, ry: f32, rz: f32,
    ux: f32, uy: f32, uz: f32,
    fx: f32, fy: f32, fz: f32,
    hx: f32, hy: f32, hz: f32,
    min_ndotf: f32,
    channel_mask: u32,
    r: f32, g: f32, b: f32, a: f32, metallic: f32, roughness: f32, height: f32, strength: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_box_projection", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    unsafe {
        (*stack).inner.paint_3d_box_projection(
            mesh,
            layer_id,
            [ox, oy, oz],
            [rx, ry, rz],
            [ux, uy, uz],
            [fx, fy, fz],
            [hx, hy, hz],
            min_ndotf,
            dittomesh_core::MultiChannelBrush {
                channels: dittomesh_core::PbrChannelMask(channel_mask),
                base_color: [r, g, b, a],
                metallic,
                roughness,
                height,
                strength,
                ..Default::default()
            },
        )
    }
})
}

// ============================================================================
// Complete Selection & Topological Traversal Engine (C ABI for ditto3D)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_convert(
    scene: *mut DmScene, mesh_id: u64, from_domain: u32, to_domain: u32, mode: u32,
) -> u32 {
    catch_ffi_panic("dm_select_convert", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.convert_selection(
        dittomesh_core::SelectionDomain::from_u32(from_domain),
        dittomesh_core::SelectionDomain::from_u32(to_domain),
        dittomesh_core::SelectConvertMode::from_u32(mode),
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_region_boundary_loop(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_select_region_boundary_loop", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_region_boundary_loop()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_loop_inner_region(scene: *mut DmScene, mesh_id: u64, pick_smaller: u32) -> u32 {
    catch_ffi_panic("dm_select_loop_inner_region", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_loop_inner_region(pick_smaller != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_edge_chain(
    scene: *mut DmScene, mesh_id: u64, start_edge: u32,
    max_turn_angle_rad: f32, stop_at_junctions: u32, stop_at_seams: u32, stop_at_sharp: u32,
) -> u32 {
    catch_ffi_panic("dm_select_edge_chain", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_edge_chain(start_edge, max_turn_angle_rad, stop_at_junctions != 0, stop_at_seams != 0, stop_at_sharp != 0).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_edge_loop(
    scene: *mut DmScene, mesh_id: u64, start_edge: u32, stop_at_seams: u32, stop_at_sharp: u32,
) -> u32 {
    catch_ffi_panic("dm_select_edge_loop", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_edge_loop(start_edge, stop_at_seams != 0, stop_at_sharp != 0).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_edge_ring_nth(
    scene: *mut DmScene, mesh_id: u64, start_edge: u32, step_nth: u32, offset: u32,
) -> u32 {
    catch_ffi_panic("dm_select_edge_ring_nth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_edge_ring_nth(start_edge, step_nth, offset).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_face_loop(
    scene: *mut DmScene, mesh_id: u64, start_face: u32, guide_edge: u32,
) -> u32 {
    catch_ffi_panic("dm_select_face_loop", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_face_loop(start_face, guide_edge).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_linked_flat_faces(
    scene: *mut DmScene, mesh_id: u64, seed_face: u32, max_angle_rad: f32, coplanar_only: u32,
) -> u32 {
    catch_ffi_panic("dm_select_linked_flat_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_linked_flat_faces(seed_face, max_angle_rad, coplanar_only != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_linked_delimited(
    scene: *mut DmScene, mesh_id: u64, domain: u32, seed: u32, delimit_flags: u32, normal_angle_rad: f32,
) -> u32 {
    catch_ffi_panic("dm_select_linked_delimited", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_linked_delimited(
        dittomesh_core::SelectionDomain::from_u32(domain),
        seed,
        dittomesh_core::LinkedDelimitFlags(delimit_flags),
        normal_angle_rad,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_shortest_path_edge(
    scene: *mut DmScene, mesh_id: u64, start_edge: u32, end_edge: u32, topology_distance: u32,
) -> u32 {
    catch_ffi_panic("dm_select_shortest_path_edge", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_shortest_path_edge(start_edge, end_edge, topology_distance != 0).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_shortest_path_face(
    scene: *mut DmScene, mesh_id: u64, start_face: u32, end_face: u32, fill_region: u32,
) -> u32 {
    catch_ffi_panic("dm_select_shortest_path_face", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_shortest_path_face(start_face, end_face, fill_region != 0).len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_more(scene: *mut DmScene, mesh_id: u64, domain: u32, face_step: u32) -> u32 {
    catch_ffi_panic("dm_select_more", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_more(dittomesh_core::SelectionDomain::from_u32(domain), face_step != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_less(scene: *mut DmScene, mesh_id: u64, domain: u32, face_step: u32) -> u32 {
    catch_ffi_panic("dm_select_less", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_less(dittomesh_core::SelectionDomain::from_u32(domain), face_step != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_checker_deselect(
    scene: *mut DmScene, mesh_id: u64, domain: u32, keep_nth: u32, skip: u32, offset: u32,
) -> u32 {
    catch_ffi_panic("dm_select_checker_deselect", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_checker_deselect(dittomesh_core::SelectionDomain::from_u32(domain), keep_nth, skip, offset)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_all(scene: *mut DmScene, mesh_id: u64, domain: u32, select: u32) -> u32 {
    catch_ffi_panic("dm_select_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_all(dittomesh_core::SelectionDomain::from_u32(domain), select != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_invert(scene: *mut DmScene, mesh_id: u64, domain: u32) -> u32 {
    catch_ffi_panic("dm_select_invert", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_invert(dittomesh_core::SelectionDomain::from_u32(domain))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_random(scene: *mut DmScene, mesh_id: u64, domain: u32, ratio: f32, seed: u32) -> u32 {
    catch_ffi_panic("dm_select_random", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_random(dittomesh_core::SelectionDomain::from_u32(domain), ratio, seed)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_mirror(scene: *mut DmScene, mesh_id: u64, domain: u32, axis: u32, extend: u32) -> u32 {
    catch_ffi_panic("dm_select_mirror", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_mirror(dittomesh_core::SelectionDomain::from_u32(domain), axis, extend != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_similar(
    scene: *mut DmScene, mesh_id: u64, domain: u32, kind: u32, compare: u32, threshold: f32,
) -> u32 {
    catch_ffi_panic("dm_select_similar", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_similar(
        dittomesh_core::SelectionDomain::from_u32(domain),
        dittomesh_core::SelectSimilarKind::from_u32(kind),
        dittomesh_core::CompareOp::from_u32(compare),
        threshold,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_by_trait(scene: *mut DmScene, mesh_id: u64, kind: u32, param: f32) -> u32 {
    catch_ffi_panic("dm_select_by_trait", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_by_trait(dittomesh_core::SelectTraitKind::from_u32(kind), param)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_selected_indices(
    scene: *const DmScene, mesh_id: u64, domain: u32, out_indices: *mut u32, max_count: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_get_selected_indices", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let indices = mesh.selected_indices(dittomesh_core::SelectionDomain::from_u32(domain));
    let n = indices.len().min(max_count as usize);
    if !out_indices.is_null() && n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(indices.as_ptr(), out_indices, n); }
    }
    indices.len() as u32
})
}

// ============================================================================
// Complete Blender 5.3 Menu Algorithm Suite (C ABI for ditto3D)
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_normals_recompute_full(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_normals_recompute_full", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    dittomesh_core::menu_ops::reset_normals(mesh);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shade_faces(scene: *mut DmScene, mesh_id: u64, smooth: u32) -> u32 {
    catch_ffi_panic("dm_shade_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.shade_faces(smooth != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_normals_recalculate_inside(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_normals_recalculate_inside", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.recalculate_normals_inside()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_normals_weighted(scene: *mut DmScene, mesh_id: u64, mode: u32, weight_power: f32) -> u32 {
    catch_ffi_panic("dm_normals_weighted", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.compute_weighted_normals(dittomesh_core::WeightedNormalMode::from_u32(mode), weight_power)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_normals_smooth(scene: *mut DmScene, mesh_id: u64, factor: f32, iterations: u32) -> u32 {
    catch_ffi_panic("dm_normals_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.smooth_normals(factor, iterations)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_normals_spherize(scene: *mut DmScene, mesh_id: u64, cx: f32, cy: f32, cz: f32, factor: f32) -> u32 {
    catch_ffi_panic("dm_normals_spherize", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.spherize_normals([cx, cy, cz], factor)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_shade_auto_smooth(scene: *mut DmScene, mesh_id: u64, angle_rad: f32) -> u32 {
    catch_ffi_panic("dm_shade_auto_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.shade_auto_smooth(angle_rad)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_clean_delete_loose(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_clean_delete_loose", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.delete_loose()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_clean_make_planar_faces(scene: *mut DmScene, mesh_id: u64, factor: f32, iterations: u32) -> u32 {
    catch_ffi_panic("dm_clean_make_planar_faces", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.make_planar_faces(factor, iterations)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_snap_to_symmetry(scene: *mut DmScene, mesh_id: u64, axis: u32, threshold: f32, factor: f32, pos_to_neg: u32) -> u32 {
    catch_ffi_panic("dm_mesh_snap_to_symmetry", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.snap_to_symmetry(axis, threshold, factor, pos_to_neg != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_snap_to_symmetry_ex(
    scene: *mut DmScene,
    mesh_id: u64,
    axis_mask: u32,
    radial_axis: u32,
    radial_count: u32,
    ox: f32,
    oy: f32,
    oz: f32,
    threshold: f32,
    factor: f32,
    pos_to_neg: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_snap_to_symmetry_ex", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.snap_to_symmetry_with_symmetry(
        axis_mask,
        radial_axis,
        radial_count,
        [ox, oy, oz],
        threshold,
        factor,
        pos_to_neg != 0,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_split_selection(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_mesh_split_selection", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.split_selection()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_merge_at_center(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_mesh_merge_at_center", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.merge_selected_at_center()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_origin(scene: *mut DmScene, mesh_id: u64, mode: u32) -> i32 {
    catch_ffi_panic("dm_mesh_set_origin", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.set_origin(dittomesh_core::OriginMode::from_u32(mode));
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edge_rotate(scene: *mut DmScene, mesh_id: u64, edge_id: u32, cw: u32) -> i32 {
    catch_ffi_panic("dm_edge_rotate", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if mesh.rotate_edge(edge_id, cw != 0) { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_face_beautify_fill(scene: *mut DmScene, mesh_id: u64, max_angle_rad: f32, max_passes: u32) -> u32 {
    catch_ffi_panic("dm_face_beautify_fill", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.beautify_fill(max_angle_rad, max_passes)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edge_unsubdivide(scene: *mut DmScene, mesh_id: u64, iterations: u32) -> EditResult {
    catch_ffi_panic("dm_edge_unsubdivide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.unsubdivide(iterations)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_side_of_active(scene: *mut DmScene, mesh_id: u64, domain: u32, active_idx: u32, axis: u32, positive_side: u32, threshold: f32) -> u32 {
    catch_ffi_panic("dm_select_side_of_active", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_side_of_active(dittomesh_core::SelectionDomain::from_u32(domain), active_idx, axis, positive_side != 0, threshold)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_mask_sharpen(scene: *mut DmScene, mesh_id: u64, contrast: f32) -> u32 {
    catch_ffi_panic("dm_sculpt_mask_sharpen", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_sharpen(contrast)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_sculpt_face_set_from_masked(scene: *mut DmScene, mesh_id: u64, threshold: f32, new_face_set_id: i32) -> u32 {
    catch_ffi_panic("dm_sculpt_face_set_from_masked", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.face_set_from_masked(threshold, new_face_set_id)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_randomize_islands(scene: *mut DmScene, mesh_id: u64, off_u: f32, off_v: f32, max_rot_rad: f32, scale_min: f32, scale_max: f32, seed: u32) -> u32 {
    catch_ffi_panic("dm_uv_randomize_islands", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_randomize_islands([off_u, off_v], max_rot_rad, [scale_min, scale_max], seed) as u32
})
}

// ============================================================================
// Zero-Dep Scene Interchange (glTF 2.0 GLB / USD ASCII / FBX ASCII) & EXR/PNG
// ============================================================================

/// The mesh as it shows, with its live modifiers. Files have no place for those.
fn exported(mesh: &Mesh) -> std::borrow::Cow<'_, Mesh> {
    let mesh = mesh.without_clip();
    if !mesh.modifiers.has_enabled() {
        return mesh;
    }
    let mut shown = mesh.evaluate_modifiers();
    shown.name.clone_from(&mesh.name);
    shown.material_names.clone_from(&mesh.material_names);
    shown.hidden_backs.clone_from(&mesh.hidden_backs);
    std::borrow::Cow::Owned(shown)
}

fn exported_skeleton(mesh: &Mesh, skel: *const DmSkeleton) -> Option<dittomesh_core::Skeleton> {
    let skel = unsafe { skel.as_ref() }?;
    dittomesh_core::io_scene::exported_skeleton(mesh, &skel.inner)
}

/// The mesh and the bones for a file that has room for clips.
fn exported_rig(mesh: &Mesh, skel: *const DmSkeleton) -> (std::borrow::Cow<'_, Mesh>, Option<dittomesh_core::Skeleton>) {
    let clips = unsafe { skel.as_ref() }.and_then(|skel| dittomesh_core::io_scene::exported_clips(mesh, &skel.inner));
    match clips {
        Some((rest, bones)) => (std::borrow::Cow::Owned(exported(&rest).into_owned()), Some(bones)),
        None => (exported(mesh), exported_skeleton(mesh, skel)),
    }
}

fn into_boxed_c_bytes(mut v: Vec<u8>, out_len: *mut usize) -> *mut u8 {
    if v.is_empty() {
        if !out_len.is_null() { unsafe { *out_len = 0; } }
        return std::ptr::null_mut();
    }
    v.shrink_to_fit();
    let len = v.len();
    let boxed = v.into_boxed_slice();
    let ptr = Box::into_raw(boxed) as *mut u8;
    if !out_len.is_null() {
        unsafe { *out_len = len; }
    }
    ptr
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_bytes_free(ptr: *mut u8, len: usize) {
    catch_ffi_panic("dm_bytes_free", FfiFallback::ffi_fallback(), || {
    if ptr.is_null() || len == 0 { return; }
    let s = std::ptr::slice_from_raw_parts_mut(ptr, len);
    unsafe { drop(Box::from_raw(s)); }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_glb_scene(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_io_export_glb_scene", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let (mesh, bones) = exported_rig(mesh, skel);
    let bytes = dittomesh_core::io_scene::export_glb_scene(&mesh, bones.as_ref(), &[]);
    into_boxed_c_bytes(bytes, out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_glb_scene_pbr(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    stack: *const DmMaterialStack,
    texture_format: u32,
    out_len: *mut usize,
) -> *mut u8 {
    let stack = stack.cast_mut();
    unsafe { dm_io_export_glb_scene_with_stacks(scene, mesh_id, skel, &raw const stack, 1, texture_format, out_len) }
}

/// `dm_io_export_glb_scene_pbr` for a mesh with several stacks: each material gets the textures of the stack that belongs to
/// it. A material without a stack has no textures.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_glb_scene_with_stacks(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    texture_format: u32,
    out_len: *mut usize,
) -> *mut u8 {
    use dittomesh_core::io_scene::TextureFormat;
    let format = match texture_format {
        1 => TextureFormat::Webp,
        2 => TextureFormat::Jpeg,
        _ => TextureFormat::Png,
    };
    catch_ffi_panic("dm_io_export_glb_scene_pbr", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let (mesh, bones) = exported_rig(mesh, skel);
    let mut stacks = unsafe { stacks_in(stacks, stack_count) };
    let bytes = dittomesh_core::io_scene::export_glb_scene_with_stacks(&mesh, bones.as_ref(), &[], &shown(&mut stacks), format);
    into_boxed_c_bytes(bytes, out_len)
})
}

/// File `index` of a MaterialX document with an OpenPBR material for every material slot of a mesh: the document
/// `<name>.mtlx` first, then its textures one by one, which belong in `folder` beside it. An empty `folder` puts them next to
/// the document. The buffer holds the length of the file's path as four little-endian bytes, the path in UTF-8, and then the
/// file. Returns null after the last file. Caller frees the buffer with `dm_bytes_free`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_io_export_material_file(
    scene: *const DmScene,
    mesh_id: u64,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    name: *const std::ffi::c_char,
    folder: *const std::ffi::c_char,
    index: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_io_export_material_file", FfiFallback::ffi_fallback(), || {
        if !out_len.is_null() {
            unsafe { *out_len = 0 };
        }
        let Some(mesh) = (unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id)) else { return std::ptr::null_mut() };
        let text = |text: *const std::ffi::c_char| if text.is_null() { "" } else { unsafe { std::ffi::CStr::from_ptr(text) }.to_str().unwrap_or("") };
        let mut stacks = unsafe { stacks_in(stacks, stack_count) };
        let file = dittomesh_core::io_scene::export_material_file(&exported(mesh), &shown(&mut stacks), text(name), text(folder), index as usize);
        let Some(file) = file else { return std::ptr::null_mut() };
        let mut bytes = (file.path.len() as u32).to_le_bytes().to_vec();
        bytes.extend_from_slice(file.path.as_bytes());
        bytes.extend_from_slice(&file.bytes);
        into_boxed_c_bytes(bytes, out_len)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_import_glb_scene(
    scene: *mut DmScene,
    bytes: *const u8,
    len: usize,
    out_skel: *mut *mut DmSkeleton,
) -> u64 {
    catch_ffi_panic("dm_io_import_glb_scene", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bytes.is_null() || len == 0 {
        set_last_error("dm_io_import_glb_scene: null scene or empty input buffer");
        return DM_INVALID_MESH_ID;
    }
    let slice = unsafe { slice::from_raw_parts(bytes, len) };
    let asset = match dittomesh_core::io_scene::import_glb_scene_undecoded(slice) {
        Ok(a) => { clear_last_error(); a }
        Err(e) => { set_last_error(format!("GLB import failed: {e}")); return DM_INVALID_MESH_ID; }
    };
    if !out_skel.is_null() {
        let sk_ptr = asset.skeleton.map(|s| Box::into_raw(Box::new(DmSkeleton::new(s)))).unwrap_or(std::ptr::null_mut());
        unsafe { *out_skel = sk_ptr; }
    }
    unsafe { (*scene).inner.add_mesh(asset.mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_usda(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_io_export_usda", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let bones = exported_skeleton(mesh, skel);
    let text = dittomesh_core::io_scene::export_usda(&exported(mesh), bones.as_ref());
    into_boxed_c_bytes(text.into_bytes(), out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_import_usda(
    scene: *mut DmScene,
    bytes: *const u8,
    len: usize,
    out_skel: *mut *mut DmSkeleton,
) -> u64 {
    catch_ffi_panic("dm_io_import_usda", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bytes.is_null() || len == 0 { return DM_INVALID_MESH_ID; }
    let bytes = unsafe { slice::from_raw_parts(bytes, len) };
    if bytes.starts_with(b"PXR-USDC") {
        set_last_error("USD import failed: only text files (.usda) can be read, and this one is binary");
        return DM_INVALID_MESH_ID;
    }
    let asset = match dittomesh_core::io_scene::import_usda(&String::from_utf8_lossy(bytes)) {
        Ok(a) => { clear_last_error(); a }
        Err(e) => { set_last_error(format!("USD import failed: {e}")); return DM_INVALID_MESH_ID; }
    };
    if !out_skel.is_null() {
        let sk_ptr = asset.skeleton.map(|s| Box::into_raw(Box::new(DmSkeleton::new(s)))).unwrap_or(std::ptr::null_mut());
        unsafe { *out_skel = sk_ptr; }
    }
    unsafe { (*scene).inner.add_mesh(asset.mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_fbx_ascii(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_io_export_fbx_ascii", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let (mesh, bones) = exported_rig(mesh, skel);
    let text = dittomesh_core::io_scene::export_fbx_ascii(&mesh, bones.as_ref());
    into_boxed_c_bytes(text.into_bytes(), out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_import_fbx_ascii(
    scene: *mut DmScene,
    bytes: *const u8,
    len: usize,
    out_skel: *mut *mut DmSkeleton,
) -> u64 {
    catch_ffi_panic("dm_io_import_fbx_ascii", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bytes.is_null() || len == 0 { return DM_INVALID_MESH_ID; }
    let Ok(text) = std::str::from_utf8(unsafe { slice::from_raw_parts(bytes, len) }) else { return DM_INVALID_MESH_ID; };
    let Ok(asset) = dittomesh_core::io_scene::import_fbx_ascii(text) else { return DM_INVALID_MESH_ID; };
    if !out_skel.is_null() {
        let sk_ptr = asset.skeleton.map(|s| Box::into_raw(Box::new(DmSkeleton::new(s)))).unwrap_or(std::ptr::null_mut());
        unsafe { *out_skel = sk_ptr; }
    }
    unsafe { (*scene).inner.add_mesh(asset.mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_exr(
    stack: *const DmMaterialStack,
    use_half_f16: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_export_exr", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return std::ptr::null_mut(); }
    let depth = if use_half_f16 != 0 {
        dittomesh_core::ColorDepth::F16Half
    } else {
        dittomesh_core::ColorDepth::F32Float
    };
    let st = blended(stack);
    let bytes = dittomesh_core::image_io::encode_exr_pbr_set(&st.export_set(), depth);
    into_boxed_c_bytes(bytes, out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_png(
    stack: *const DmMaterialStack,
    channel_idx: u32,
    bits16: u32,
    srgb: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_export_png", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return std::ptr::null_mut(); }
    let st = blended(stack);
    let tex = match channel_idx {
        4 => std::borrow::Cow::Owned(st.export_normal()),
        5 => std::borrow::Cow::Owned(st.fit_glow(st.composite.emissive.to_tex2d())),
        6 => std::borrow::Cow::Owned(st.composite.ao.to_tex2d()),
        7 => match st.export_baked_height() {
            Some(map) => std::borrow::Cow::Owned(map),
            None => return std::ptr::null_mut(),
        },
        code => st.composite.channel(code).unwrap_or(std::borrow::Cow::Borrowed(&st.composite.base_color)),
    };
    let mut tex = tex.into_owned();
    st.fill_gaps([&mut tex]);
    let bytes = dittomesh_core::image_io::encode_png(&tex.flipped_v(), bits16 != 0 || channel_idx == 7, srgb != 0);
    into_boxed_c_bytes(bytes, out_len)
})
}

/// Fills the space between the UV islands in a picture that was packed from the stack, for a file. `pixels` has as many as
/// the texture, with the top row first. Returns 0 if `count` is another number.
///
/// # Safety
/// `pixels` holds `count` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_fill_gaps_argb_flipped(stack: *const DmMaterialStack, pixels: *mut i32, count: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_fill_gaps_argb_flipped", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || pixels.is_null() { return 0; }
    let pixels = unsafe { std::slice::from_raw_parts_mut(pixels.cast::<u32>(), count as usize) };
    i32::from(blended(stack).fill_picture_gaps(pixels))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_webp(
    stack: *const DmMaterialStack,
    channel_idx: u32,
    srgb: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_export_webp", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return std::ptr::null_mut(); }
    let st = blended(stack);
    let tex = match channel_idx {
        4 => std::borrow::Cow::Owned(st.export_normal()),
        5 => std::borrow::Cow::Owned(st.fit_glow(st.composite.emissive.to_tex2d())),
        6 => std::borrow::Cow::Owned(st.composite.ao.to_tex2d()),
        code => st.composite.channel(code).unwrap_or(std::borrow::Cow::Borrowed(&st.composite.base_color)),
    };
    let mut tex = tex.into_owned();
    st.fill_gaps([&mut tex]);
    let bytes = dittomesh_core::image_io::encode_webp_lossless(&tex.flipped_v(), srgb != 0);
    into_boxed_c_bytes(bytes, out_len)
})
}

// ============================================================================
// Bézier F-Curve & NLA Multi-Track Animation Engine (DmNlaStack)
// ============================================================================

pub struct DmNlaStack {
    pub inner: dittomesh_core::NlaStack,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_nla_create() -> *mut DmNlaStack {
    catch_ffi_panic("dm_nla_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmNlaStack { inner: dittomesh_core::NlaStack::new() }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_destroy(stack: *mut DmNlaStack) {
    catch_ffi_panic("dm_nla_destroy", FfiFallback::ffi_fallback(), || {
    if !stack.is_null() {
        unsafe { drop(Box::from_raw(stack)); }
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_add_track(stack: *mut DmNlaStack, name: *const std::os::raw::c_char) -> u32 {
    catch_ffi_panic("dm_nla_add_track", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return u32::MAX; }
    let n = if name.is_null() { "Track" } else { unsafe { std::ffi::CStr::from_ptr(name).to_str().unwrap_or("Track") } };
    unsafe { (*stack).inner.add_track(n) as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_add_fcurve_strip(
    stack: *mut DmNlaStack,
    track_idx: u32,
    start_frame: f32,
    end_frame: f32,
    blend_mode: u32,
    influence: f32,
    data_path: *const std::os::raw::c_char,
    frames: *const f32,
    values: *const f32,
    key_count: u32,
) -> i32 {
    catch_ffi_panic("dm_nla_add_fcurve_strip", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || data_path.is_null() || frames.is_null() || values.is_null() || key_count == 0 {
        return 0;
    }
    let st = unsafe { &mut (*stack).inner };
    let Some(track) = st.tracks.get_mut(track_idx as usize) else { return 0; };
    let path = unsafe { std::ffi::CStr::from_ptr(data_path).to_str().unwrap_or("value") };
    let fs = unsafe { slice::from_raw_parts(frames, key_count as usize) };
    let vs = unsafe { slice::from_raw_parts(values, key_count as usize) };
    let mut fc = dittomesh_core::FCurve::new(path, 0);
    for i in 0..key_count as usize {
        fc.add_bezier(fs[i], vs[i]);
    }
    let mut strip = dittomesh_core::NlaStrip::new(path, start_frame, end_frame);
    strip.influence = influence;
    strip.blend_mode = match blend_mode {
        1 => dittomesh_core::NlaBlendMode::Add,
        2 => dittomesh_core::NlaBlendMode::Subtract,
        3 => dittomesh_core::NlaBlendMode::Multiply,
        4 => dittomesh_core::NlaBlendMode::Combine,
        _ => dittomesh_core::NlaBlendMode::Replace,
    };
    strip.fcurves.push(fc);
    track.strips.push(strip);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_evaluate_scalar(
    stack: *const DmNlaStack,
    frame: f32,
    data_path: *const std::os::raw::c_char,
) -> f32 {
    catch_ffi_panic("dm_nla_evaluate_scalar", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || data_path.is_null() { return 0.0; }
    let path = unsafe { std::ffi::CStr::from_ptr(data_path).to_str().unwrap_or("") };
    let map = unsafe { (*stack).inner.evaluate_fcurves(frame) };
    map.get(path).copied().unwrap_or(0.0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_apply_to_shape_keys(
    stack: *const DmNlaStack,
    scene: *mut DmScene,
    mesh_id: u64,
    frame: f32,
) -> u32 {
    catch_ffi_panic("dm_nla_apply_to_shape_keys", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let updated = unsafe { (*stack).inner.apply_to_shape_keys(frame, &mut mesh.shape_keys) };
    if updated > 0 {
        let _ = mesh.evaluate_shape_keys();
    }
    updated
})
}

// ============================================================================
// General Procedural Geometry Nodes DAG VM (DmGeoGraph)
// ============================================================================

pub struct DmGeoGraph {
    pub inner: dittomesh_core::GeoNodeGraph,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_geo_graph_create() -> *mut DmGeoGraph {
    catch_ffi_panic("dm_geo_graph_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmGeoGraph { inner: dittomesh_core::GeoNodeGraph::new() }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_destroy(g: *mut DmGeoGraph) {
    catch_ffi_panic("dm_geo_graph_destroy", FfiFallback::ffi_fallback(), || {
    if !g.is_null() {
        unsafe { drop(Box::from_raw(g)); }
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_cube(g: *mut DmGeoGraph, size: f32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_cube", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe { (*g).inner.add_node(dittomesh_core::GeoNodeOp::PrimitiveCube { size }).0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_icosphere(g: *mut DmGeoGraph, radius: f32, subdivisions: u32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_icosphere", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe { (*g).inner.add_node(dittomesh_core::GeoNodeOp::PrimitiveIcosphere { radius, subdivisions }).0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_curve_helix(g: *mut DmGeoGraph, radius: f32, height: f32, turns: f32, resolution: u32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_curve_helix", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe { (*g).inner.add_node(dittomesh_core::GeoNodeOp::CurveHelix { radius, height, turns, resolution }).0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_curve_to_mesh(g: *mut DmGeoGraph, curve_node: u32, profile_radius: f32, profile_sides: u32, fill_caps: u32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_curve_to_mesh", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe {
        (*g).inner.add_node(dittomesh_core::GeoNodeOp::CurveToMesh {
            curve: dittomesh_core::GeoNodeId(curve_node),
            profile_radius,
            profile_sides,
            fill_caps: fill_caps != 0,
        }).0
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_set_position_noise(g: *mut DmGeoGraph, input: u32, scale: f32, amplitude: f32, octaves: u32, seed: u32, along_normal: u32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_set_position_noise", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe {
        (*g).inner.add_node(dittomesh_core::GeoNodeOp::SetPositionNoise {
            input: dittomesh_core::GeoNodeId(input),
            scale,
            amplitude,
            octaves,
            seed,
            along_normal: along_normal != 0,
        }).0
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_distribute_points(g: *mut DmGeoGraph, input: u32, count: u32, min_distance: f32, seed: u32) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_distribute_points", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe {
        (*g).inner.add_node(dittomesh_core::GeoNodeOp::DistributePointsOnFaces {
            input: dittomesh_core::GeoNodeId(input),
            count,
            min_distance,
            seed,
        }).0
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_add_instance_on_points(
    g: *mut DmGeoGraph,
    points: u32,
    instance: u32,
    align_to_normal: u32,
    scale_min: f32,
    scale_max: f32,
    random_yaw: u32,
    seed: u32,
) -> u32 {
    catch_ffi_panic("dm_geo_graph_add_instance_on_points", FfiFallback::ffi_fallback(), || {
    if g.is_null() { return u32::MAX; }
    unsafe {
        (*g).inner.add_node(dittomesh_core::GeoNodeOp::InstanceOnPoints {
            points: dittomesh_core::GeoNodeId(points),
            instance: dittomesh_core::GeoNodeId(instance),
            align_to_normal: align_to_normal != 0,
            scale_min,
            scale_max,
            random_yaw: random_yaw != 0,
            seed,
        }).0
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_set_output(g: *mut DmGeoGraph, node_id: u32) {
    catch_ffi_panic("dm_geo_graph_set_output", FfiFallback::ffi_fallback(), || {
    if !g.is_null() {
        unsafe { (*g).inner.set_output(dittomesh_core::GeoNodeId(node_id)); }
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_geo_graph_evaluate_into_scene(g: *mut DmGeoGraph, scene: *mut DmScene) -> u64 {
    catch_ffi_panic("dm_geo_graph_evaluate_into_scene", FfiFallback::ffi_fallback(), || {
    if g.is_null() || scene.is_null() { return DM_INVALID_MESH_ID; }
    let Ok(mesh) = (unsafe { (*g).inner.evaluate_output() }) else { return DM_INVALID_MESH_ID; };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

const GEO_BYTECODE_PARAM_STRIDE: usize = 9;

fn build_geo_node_op(
    kind: u32,
    in0: u32,
    in1: u32,
    p: &[f32],
) -> Option<dittomesh_core::GeoNodeOp> {
    use dittomesh_core::{BooleanOp, GeoNodeId, GeoNodeOp};
    let f = |i: usize, def: f32| {
        let v = p.get(i).copied().unwrap_or(def);
        if v.is_finite() { v } else { def }
    };
    let u = |i: usize, def: u32, lo: u32, hi: u32| (f(i, def as f32).round() as i64).clamp(lo as i64, hi as i64) as u32;
    let id0 = GeoNodeId(in0);
    let id1 = GeoNodeId(in1);
    match kind {
        0 => Some(GeoNodeOp::PrimitiveCube { size: f(0, 2.0).clamp(0.05, 100.0) }),
        1 => Some(GeoNodeOp::PrimitiveIcosphere {
            radius: f(0, 1.0).clamp(0.05, 100.0),
            subdivisions: u(1, 2, 0, 5),
        }),
        2 => Some(GeoNodeOp::PrimitiveUvSphere {
            radius: f(0, 1.0).clamp(0.05, 100.0),
            segments: u(1, 24, 3, 96),
            rings: u(2, 16, 3, 64),
        }),
        3 => Some(GeoNodeOp::PrimitiveCylinder {
            radius: f(0, 1.0).clamp(0.05, 100.0),
            depth: f(1, 2.0).clamp(0.05, 100.0),
            vertices: u(2, 24, 3, 96),
            cap_ends: f(3, 1.0) >= 0.5,
        }),
        4 => Some(GeoNodeOp::PrimitiveCone {
            radius_bottom: f(0, 1.0).clamp(0.0, 100.0),
            radius_top: f(1, 0.0).clamp(0.0, 100.0),
            depth: f(2, 2.0).clamp(0.05, 100.0),
            vertices: u(3, 24, 3, 96),
            cap_ends: f(4, 1.0) >= 0.5,
        }),
        5 => Some(GeoNodeOp::PrimitiveTorus {
            major_radius: f(0, 1.0).clamp(0.05, 100.0),
            minor_radius: f(1, 0.35).clamp(0.02, 50.0),
            major_segs: u(2, 28, 3, 96),
            minor_segs: u(3, 16, 3, 64),
        }),
        6 => Some(GeoNodeOp::PrimitiveGrid {
            width: f(0, 4.0).clamp(0.1, 100.0),
            depth: f(1, 4.0).clamp(0.1, 100.0),
            cols: u(2, 16, 1, 96),
            rows: u(3, 16, 1, 96),
        }),
        7 => Some(GeoNodeOp::PrimitiveCapsule {
            radius: f(0, 0.6).clamp(0.05, 50.0),
            height: f(1, 1.6).clamp(0.05, 100.0),
            segments: u(2, 24, 4, 64),
            hemi_rings: u(3, 8, 2, 32),
        }),
        10 => Some(GeoNodeOp::CurveLine {
            start: [f(0, 0.0), f(1, 0.0), f(2, 0.0)],
            end: [f(3, 0.0), f(4, 2.5), f(5, 0.0)],
            count: u(6, 16, 2, 256),
        }),
        11 => Some(GeoNodeOp::CurveCircle {
            radius: f(0, 1.2).clamp(0.05, 100.0),
            resolution: u(1, 32, 3, 256),
        }),
        12 => Some(GeoNodeOp::CurveHelix {
            radius: f(0, 0.8).clamp(0.05, 100.0),
            height: f(1, 2.4).clamp(0.05, 100.0),
            turns: f(2, 3.0).clamp(0.25, 24.0),
            resolution: u(3, 48, 4, 256),
        }),
        20 => Some(GeoNodeOp::Transform {
            input: id0,
            translate: [f(0, 0.0), f(1, 0.0), f(2, 0.0)],
            rotate_euler: [f(3, 0.0).to_radians(), f(4, 0.0).to_radians(), f(5, 0.0).to_radians()],
            scale: [f(6, 1.0).clamp(0.01, 50.0), f(7, 1.0).clamp(0.01, 50.0), f(8, 1.0).clamp(0.01, 50.0)],
        }),
        21 => Some(GeoNodeOp::SetPositionNoise {
            input: id0,
            scale: f(0, 2.5).clamp(0.05, 50.0),
            amplitude: f(1, 0.25).clamp(-10.0, 10.0),
            octaves: u(2, 3, 1, 8),
            seed: u(3, 1, 0, 1_000_000),
            along_normal: f(4, 1.0) >= 0.5,
        }),
        22 => Some(GeoNodeOp::SubdivideMesh { input: id0, levels: u(0, 1, 1, 3) }),
        23 => Some(GeoNodeOp::Solidify {
            input: id0,
            thickness: f(0, 0.08).clamp(0.002, 5.0),
            offset: f(1, 0.0).clamp(-1.0, 1.0),
        }),
        24 => Some(GeoNodeOp::ExtrudeMesh { input: id0, offset: f(0, 0.2).clamp(-5.0, 5.0) }),
        25 => Some(GeoNodeOp::VoxelRemesh {
            input: id0,
            voxel_size: f(0, 0.12).clamp(0.02, 2.0),
            smooth_iters: u(1, 2, 0, 12),
            follow_uvs: f(2, 0.0) >= 0.5,
        }),
        26 => Some(GeoNodeOp::MergeByDistance { input: id0, threshold: f(0, 0.02).clamp(0.0, 2.0) }),
        27 => Some(GeoNodeOp::DualMesh { input: id0 }),
        28 => Some(GeoNodeOp::ConvexHull { input: id0 }),
        29 => Some(GeoNodeOp::Triangulate { input: id0 }),
        30 => Some(GeoNodeOp::SetShadeSmooth { input: id0, smooth: f(0, 1.0) >= 0.5 }),
        31 => Some(GeoNodeOp::DeleteGeometryByAxis {
            input: id0,
            axis: u(0, 1, 0, 2) as u8,
            min: f(1, -10.0),
            max: f(2, 0.0),
            invert: f(3, 0.0) >= 0.5,
        }),
        32 => Some(GeoNodeOp::CurveToMesh {
            curve: id0,
            profile_radius: f(0, 0.14).clamp(0.005, 10.0),
            profile_sides: u(1, 12, 3, 48),
            fill_caps: f(2, 1.0) >= 0.5,
        }),
        33 => Some(GeoNodeOp::MeshToPoints { input: id0 }),
        34 => Some(GeoNodeOp::DistributePointsOnFaces {
            input: id0,
            count: u(0, 24, 1, 512),
            min_distance: f(1, 0.15).clamp(0.0, 10.0),
            seed: u(2, 7, 0, 1_000_000),
        }),
        40 => {
            let mut list = Vec::with_capacity(2);
            if in0 != u32::MAX { list.push(id0); }
            if in1 != u32::MAX { list.push(id1); }
            Some(GeoNodeOp::JoinGeometry(list))
        }
        41 => {
            let op = match u(0, 0, 0, 2) {
                1 => BooleanOp::Difference,
                2 => BooleanOp::Intersect,
                _ => BooleanOp::Union,
            };
            Some(GeoNodeOp::Boolean { a: id0, b: id1, op })
        }
        42 => Some(GeoNodeOp::InstanceOnPoints {
            points: id0,
            instance: id1,
            align_to_normal: f(0, 1.0) >= 0.5,
            scale_min: f(1, 0.6).clamp(0.02, 20.0),
            scale_max: f(2, 1.3).clamp(0.02, 20.0),
            random_yaw: f(3, 1.0) >= 0.5,
            seed: u(4, 7, 0, 1_000_000),
        }),
        _ => None,
    }
}

/// Evaluates an entire flat-encoded Geometry Nodes DAG atomically into `target_mesh_id` (updating it in-place
/// when `target_mesh_id != 0` and present in `scene`, or spawning a new mesh otherwise).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_geo_graph_eval_bytecode(
    scene: *mut DmScene,
    target_mesh_id: u64,
    node_count: u32,
    kinds: *const u32,
    in0s: *const u32,
    in1s: *const u32,
    params: *const f32,
    output_idx: u32,
) -> u64 {
    catch_ffi_panic("dm_geo_graph_eval_bytecode", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    if scene.is_null() || node_count == 0 || kinds.is_null() || in0s.is_null() || in1s.is_null() || params.is_null() {
        return DM_INVALID_MESH_ID;
    }
    let count = (node_count as usize).min(256);
    let kinds_sl = unsafe { std::slice::from_raw_parts(kinds, count) };
    let in0_sl = unsafe { std::slice::from_raw_parts(in0s, count) };
    let in1_sl = unsafe { std::slice::from_raw_parts(in1s, count) };
    let params_sl = unsafe { std::slice::from_raw_parts(params, count * GEO_BYTECODE_PARAM_STRIDE) };

    let sc_ref = unsafe { &(*scene).inner };
    let mut graph = dittomesh_core::GeoNodeGraph::new();
    for i in 0..count {
        let p = &params_sl[i * GEO_BYTECODE_PARAM_STRIDE..(i + 1) * GEO_BYTECODE_PARAM_STRIDE];
        let op = if kinds_sl[i] == 29 {
            let src_id = ((p[0].max(0.0) as u64) & 0xFFFF)
                | (((p[1].max(0.0) as u64) & 0xFFFF) << 16)
                | (((p[2].max(0.0) as u64) & 0xFFFF) << 32);
            match sc_ref.get(src_id) {
                Some(src_mesh) => dittomesh_core::GeoNodeOp::ExternalMesh(src_mesh.bare_copy()),
                None => {
                    set_last_error(&format!("Scene mesh {src_id} not found for SceneObject node"));
                    return DM_INVALID_MESH_ID;
                }
            }
        } else {
            match build_geo_node_op(kinds_sl[i], in0_sl[i], in1_sl[i], p) {
                Some(op) => op,
                None => {
                    set_last_error(&format!("Unknown geo node kind {}", kinds_sl[i]));
                    return DM_INVALID_MESH_ID;
                }
            }
        };
        graph.add_node(op);
    }
    let out_id = if (output_idx as usize) < count { output_idx } else { (count - 1) as u32 };
    graph.set_output(dittomesh_core::GeoNodeId(out_id));
    let mesh = match graph.evaluate_output() {
        Ok(m) => m,
        Err(e) => {
            set_last_error(&e);
            return DM_INVALID_MESH_ID;
        }
    };
    let sc = unsafe { &mut (*scene).inner };
    sc.put_generated(target_mesh_id, mesh)
})
}

// ============================================================================
// XPBD Cloth / Soft-Body & 3D Rigid-Body Physics Solvers
// ============================================================================

pub struct DmClothSim {
    pub inner: dittomesh_core::ClothSim,
}

pub struct DmRigidWorld {
    pub inner: dittomesh_core::RigidBodyWorld,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_create(
    scene: *const DmScene,
    mesh_id: u64,
    use_pressure: u32,
    pressure: f32,
    stretch_compliance: f32,
    bend_compliance: f32,
) -> *mut DmClothSim {
    catch_ffi_panic("dm_cloth_create", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let mut params = dittomesh_core::ClothParams::default();
    params.use_pressure = use_pressure != 0;
    params.pressure = pressure;
    params.stretch_compliance = stretch_compliance.max(0.0);
    params.bend_compliance = bend_compliance.max(0.0);
    Box::into_raw(Box::new(DmClothSim { inner: dittomesh_core::ClothSim::from_mesh(mesh, params) }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_destroy(sim: *mut DmClothSim) {
    catch_ffi_panic("dm_cloth_destroy", FfiFallback::ffi_fallback(), || {
    if !sim.is_null() {
        unsafe { drop(Box::from_raw(sim)); }
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_pin_y_above(sim: *mut DmClothSim, scene: *const DmScene, mesh_id: u64, y_min: f32) -> u32 {
    catch_ffi_panic("dm_cloth_pin_y_above", FfiFallback::ffi_fallback(), || {
    if sim.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    unsafe { (*sim).inner.pin_y_above(mesh, y_min) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_set_wind(sim: *mut DmClothSim, wx: f32, wy: f32, wz: f32, drag: f32) -> i32 {
    catch_ffi_panic("dm_cloth_set_wind", FfiFallback::ffi_fallback(), || {
    if sim.is_null() { return 0; }
    let p = unsafe { &mut (*sim).inner.params };
    p.wind = [wx, wy, wz];
    p.wind_drag = drag;
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_step(
    sim: *mut DmClothSim,
    scene: *mut DmScene,
    mesh_id: u64,
    dt: f32,
    substeps: u32,
    has_sphere: u32,
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    has_ground: u32,
    ground_y: f32,
) -> i32 {
    catch_ffi_panic("dm_cloth_step", FfiFallback::ffi_fallback(), || {
    if sim.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut cols = Vec::new();
    if has_ground != 0 {
        cols.push(dittomesh_core::Collider::Plane { origin: [0.0, ground_y, 0.0], normal: [0.0, 1.0, 0.0], friction: 0.4 });
    }
    if has_sphere != 0 {
        cols.push(dittomesh_core::Collider::Sphere { center: [cx, cy, cz], radius, friction: 0.35 });
    }
    unsafe { (*sim).inner.step(mesh, &cols, dt, substeps); }
    1
})
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_rigid_world_create(gravity_y: f32, has_ground: u32, ground_y: f32) -> *mut DmRigidWorld {
    catch_ffi_panic("dm_rigid_world_create", FfiFallback::ffi_fallback(), || {
    let mut w = dittomesh_core::RigidBodyWorld::new();
    w.gravity = [0.0, gravity_y, 0.0];
    w.ground_y = if has_ground != 0 { Some(ground_y) } else { None };
    Box::into_raw(Box::new(DmRigidWorld { inner: w }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_rigid_world_destroy(w: *mut DmRigidWorld) {
    catch_ffi_panic("dm_rigid_world_destroy", FfiFallback::ffi_fallback(), || {
    if !w.is_null() {
        unsafe { drop(Box::from_raw(w)); }
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_rigid_world_add_sphere(
    w: *mut DmRigidWorld,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
    mass: f32,
    restitution: f32,
    friction: f32,
) -> u32 {
    catch_ffi_panic("dm_rigid_world_add_sphere", FfiFallback::ffi_fallback(), || {
    if w.is_null() { return u32::MAX; }
    unsafe { (*w).inner.add_body(dittomesh_core::RigidBody::new_sphere([x, y, z], radius, mass, restitution, friction)) as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_rigid_world_add_box(
    w: *mut DmRigidWorld,
    x: f32,
    y: f32,
    z: f32,
    hx: f32,
    hy: f32,
    hz: f32,
    mass: f32,
    restitution: f32,
    friction: f32,
) -> u32 {
    catch_ffi_panic("dm_rigid_world_add_box", FfiFallback::ffi_fallback(), || {
    if w.is_null() { return u32::MAX; }
    unsafe { (*w).inner.add_body(dittomesh_core::RigidBody::new_box([x, y, z], [hx, hy, hz], mass, restitution, friction)) as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_rigid_world_step(w: *mut DmRigidWorld, dt: f32, substeps: u32) -> i32 {
    catch_ffi_panic("dm_rigid_world_step", FfiFallback::ffi_fallback(), || {
    if w.is_null() { return 0; }
    unsafe { (*w).inner.step(dt, substeps); }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_rigid_world_get_pose(
    w: *const DmRigidWorld,
    body_idx: u32,
    out_pos3: *mut f32,
    out_quat4: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_rigid_world_get_pose", FfiFallback::ffi_fallback(), || {
    if w.is_null() { return 0; }
    let Some(b) = (unsafe { (&(*w).inner.bodies).get(body_idx as usize) }) else { return 0; };
    if !out_pos3.is_null() {
        let p = unsafe { slice::from_raw_parts_mut(out_pos3, 3) };
        p.copy_from_slice(&b.pos);
    }
    if !out_quat4.is_null() {
        let q = unsafe { slice::from_raw_parts_mut(out_quat4, 4) };
        q.copy_from_slice(&b.rot);
    }
    1
})
}

// ============================================================================
// Additional Primitives, Curves/NURBS/Metaballs, Data Transfer & Dual Mesh
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_uv_sphere(scene: *mut DmScene, radius: f32, segments: u32, rings: u32) -> u64 {
    catch_ffi_panic("dm_mesh_create_uv_sphere", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    unsafe { (*scene).inner.add_mesh(dittomesh_core::primitives::make_uv_sphere(radius, segments, rings)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_cylinder(scene: *mut DmScene, radius: f32, depth: f32, vertices: u32, cap_ends: u32) -> u64 {
    catch_ffi_panic("dm_mesh_create_cylinder", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    unsafe { (*scene).inner.add_mesh(dittomesh_core::primitives::make_cylinder(radius, depth, vertices, cap_ends != 0)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_cone(scene: *mut DmScene, radius_bottom: f32, radius_top: f32, depth: f32, vertices: u32, cap_ends: u32) -> u64 {
    catch_ffi_panic("dm_mesh_create_cone", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    unsafe { (*scene).inner.add_mesh(dittomesh_core::primitives::make_cone(radius_bottom, radius_top, depth, vertices, cap_ends != 0)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_capsule(scene: *mut DmScene, radius: f32, height: f32, segments: u32, hemi_rings: u32) -> u64 {
    catch_ffi_panic("dm_mesh_create_capsule", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    unsafe { (*scene).inner.add_mesh(dittomesh_core::primitives::make_capsule(radius, height, segments, hemi_rings)) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_bezier_tube(
    scene: *mut DmScene,
    points_xyz: *const f32,
    point_count: u32,
    cyclic: u32,
    samples_per_seg: u32,
    radius: f32,
    sides: u32,
    fill_caps: u32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_bezier_tube", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || points_xyz.is_null() || point_count < 2 { return DM_INVALID_MESH_ID; }
    let raw = unsafe { slice::from_raw_parts(points_xyz, point_count as usize * 3) };
    let pts: Vec<[f32; 3]> = raw.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    let spline = dittomesh_core::BezierSpline3D::from_catmull_points(&pts, cyclic != 0);
    let mesh = spline.to_tube_mesh(samples_per_seg, radius, sides, fill_caps != 0);
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_create_metaballs(
    scene: *mut DmScene,
    balls_xyzr: *const f32,
    ball_count: u32,
    threshold: f32,
    voxel_size: f32,
) -> u64 {
    catch_ffi_panic("dm_mesh_create_metaballs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || balls_xyzr.is_null() || ball_count == 0 { return DM_INVALID_MESH_ID; }
    let raw = unsafe { slice::from_raw_parts(balls_xyzr, ball_count as usize * 4) };
    let mut field = dittomesh_core::MetaballField::new(threshold);
    for c in raw.chunks_exact(4) {
        let neg = c[3] < 0.0;
        field.add_ball([c[0], c[1], c[2]], c[3].abs(), neg);
    }
    let mesh = field.to_mesh(voxel_size);
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_dual(scene: *mut DmScene, mesh_id: u64) -> u64 {
    catch_ffi_panic("dm_mesh_dual", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    let Some(src) = (unsafe { (*scene).inner.get(mesh_id) }) else { return DM_INVALID_MESH_ID; };
    let dual = dittomesh_core::dual_mesh(src);
    unsafe { (*scene).inner.add_mesh(dual) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_transfer_data(
    scene: *mut DmScene,
    source_id: u64,
    target_id: u64,
    flags: u32,
    max_distance: f32,
) -> u32 {
    catch_ffi_panic("dm_mesh_transfer_data", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || source_id == target_id { return 0; }
    let inner = unsafe { &mut (*scene).inner };
    let max_d = if max_distance > 0.0 && max_distance.is_finite() { Some(max_distance) } else { None };
    with_mesh_pair_mut(inner, target_id, source_id, |dst, src| {
        let Some(src) = src else { return 0; };
        dst.push_undo_snapshot("Data Transfer");
        dittomesh_core::transfer_mesh_data(src, dst, dittomesh_core::DataTransferFlags(flags), max_d)
    })
    .unwrap_or(0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_apply_transform(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_apply_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    dittomesh_core::apply_mesh_transform(mesh);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_cloth_set_self_collision(sim: *mut DmClothSim, enabled: u32, self_thickness: f32) -> i32 {
    catch_ffi_panic("dm_cloth_set_self_collision", FfiFallback::ffi_fallback(), || {
    if sim.is_null() { return 0; }
    let p = unsafe { &mut (*sim).inner.params };
    p.enable_self_collision = enabled != 0;
    p.self_thickness = self_thickness.max(1e-4);
    1
})
}

// ============================================================================
// Binary FBX 7.4, Hair Grooming/XPBD, 3D Smoke/FLIP Fluid, Grease Pencil & Point Cache
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_export_fbx_binary(
    scene: *const DmScene,
    mesh_id: u64,
    skel: *const DmSkeleton,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_io_export_fbx_binary", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    let (mesh, bones) = exported_rig(mesh, skel);
    let bytes = dittomesh_core::io_scene::export_fbx_binary(&mesh, bones.as_ref());
    into_boxed_c_bytes(bytes, out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_io_import_fbx_auto(
    scene: *mut DmScene,
    bytes: *const u8,
    len: usize,
    out_skel: *mut *mut DmSkeleton,
) -> u64 {
    catch_ffi_panic("dm_io_import_fbx_auto", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bytes.is_null() || len == 0 {
        set_last_error("dm_io_import_fbx_auto: null scene or empty input buffer");
        return DM_INVALID_MESH_ID;
    }
    let sl = unsafe { slice::from_raw_parts(bytes, len) };
    let asset = match dittomesh_core::io_scene::import_fbx_auto(sl) {
        Ok(a) => { clear_last_error(); a }
        Err(e) => { set_last_error(format!("FBX import failed: {e}")); return DM_INVALID_MESH_ID; }
    };
    if !out_skel.is_null() {
        let sk_ptr = asset.skeleton.map(|s| Box::into_raw(Box::new(DmSkeleton::new(s)))).unwrap_or(std::ptr::null_mut());
        unsafe { *out_skel = sk_ptr; }
    }
    unsafe { (*scene).inner.add_mesh(asset.mesh) }
})
}

/// Takes the mesh of an imported file apart into the objects that the file has. Returns how many there are, or 0 when it
/// has a single one. When they fit in `out_ids`, the mesh is gone and its place is taken by the meshes written there.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_split_imported_parts(scene: *mut DmScene, mesh_id: u64, out_ids: *mut u64, cap: usize) -> usize {
    catch_ffi_panic("dm_mesh_split_imported_parts", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let scene = unsafe { &mut (*scene).inner };
    let Some(mesh) = scene.get(mesh_id) else { return 0; };
    let count = mesh.imported_parts.len();
    if count == 0 || out_ids.is_null() || cap < count { return count; }
    let Some(parts) = mesh.split_imported_parts() else { return 0; };
    scene.remove_mesh(mesh_id);
    for (i, part) in parts.into_iter().enumerate() {
        let id = scene.add_mesh(part);
        unsafe { *out_ids.add(i) = id; }
    }
    count
})
}

pub struct DmHairGroom {
    pub inner: dittomesh_core::HairGroom,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_hair_scatter_on_mesh(
    scene: *const DmScene,
    mesh_id: u64,
    strand_count: u32,
    points_per_strand: u32,
    length: f32,
    root_radius: f32,
    tip_radius: f32,
    seed: u32,
) -> *mut DmHairGroom {
    catch_ffi_panic("dm_hair_scatter_on_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null_mut(); };
    Box::into_raw(Box::new(DmHairGroom {
        inner: dittomesh_core::HairGroom::scatter_on_mesh(mesh, strand_count, points_per_strand, length, root_radius, tip_radius, seed),
    }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_hair_destroy(h: *mut DmHairGroom) {
    catch_ffi_panic("dm_hair_destroy", FfiFallback::ffi_fallback(), || {
    if !h.is_null() { unsafe { drop(Box::from_raw(h)); } }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_hair_groom_brush(
    h: *mut DmHairGroom,
    kind: u32,
    cx: f32, cy: f32, cz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
) -> u32 {
    catch_ffi_panic("dm_hair_groom_brush", FfiFallback::ffi_fallback(), || {
    if h.is_null() { return 0; }
    let bk = match kind {
        1 => dittomesh_core::GroomBrushKind::Smooth,
        2 => dittomesh_core::GroomBrushKind::Puff,
        3 => dittomesh_core::GroomBrushKind::GrowShrink,
        4 => dittomesh_core::GroomBrushKind::Cut,
        5 => dittomesh_core::GroomBrushKind::Pinch,
        6 => dittomesh_core::GroomBrushKind::Twist,
        _ => dittomesh_core::GroomBrushKind::Comb,
    };
    unsafe { (*h).inner.apply_groom_brush(bk, [cx, cy, cz], [dx, dy, dz], radius, strength) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_hair_step_physics(
    h: *mut DmHairGroom,
    gx: f32, gy: f32, gz: f32,
    wx: f32, wy: f32, wz: f32,
    stiffness: f32,
    damping: f32,
    dt: f32,
    substeps: u32,
) -> i32 {
    catch_ffi_panic("dm_hair_step_physics", FfiFallback::ffi_fallback(), || {
    if h.is_null() { return 0; }
    unsafe { (*h).inner.step_physics(&[], [gx, gy, gz], [wx, wy, wz], stiffness, damping, dt, substeps); }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_hair_to_ribbon_mesh(
    h: *const DmHairGroom,
    scene: *mut DmScene,
    cam_x: f32, cam_y: f32, cam_z: f32,
) -> u64 {
    catch_ffi_panic("dm_hair_to_ribbon_mesh", FfiFallback::ffi_fallback(), || {
    if h.is_null() || scene.is_null() { return DM_INVALID_MESH_ID; }
    let mesh = unsafe { (*h).inner.to_ribbon_mesh([cam_x, cam_y, cam_z]) };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

pub struct DmSmokeGrid {
    pub inner: dittomesh_core::SmokeGrid3D,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_smoke_create(nx: u32, ny: u32, nz: u32) -> *mut DmSmokeGrid {
    catch_ffi_panic("dm_smoke_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmSmokeGrid { inner: dittomesh_core::SmokeGrid3D::new(nx as usize, ny as usize, nz as usize) }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_smoke_destroy(s: *mut DmSmokeGrid) {
    catch_ffi_panic("dm_smoke_destroy", FfiFallback::ffi_fallback(), || {
    if !s.is_null() { unsafe { drop(Box::from_raw(s)); } }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_smoke_add_emitter(
    s: *mut DmSmokeGrid,
    cx: f32, cy: f32, cz: f32,
    radius: f32,
    density: f32,
    temp: f32,
    vx: f32, vy: f32, vz: f32,
) -> i32 {
    catch_ffi_panic("dm_smoke_add_emitter", FfiFallback::ffi_fallback(), || {
    if s.is_null() { return 0; }
    unsafe { (*s).inner.add_sphere_emitter([cx, cy, cz], radius, density, temp, [vx, vy, vz]); }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_smoke_step(s: *mut DmSmokeGrid, dt: f32, pressure_iters: u32) -> i32 {
    catch_ffi_panic("dm_smoke_step", FfiFallback::ffi_fallback(), || {
    if s.is_null() { return 0; }
    unsafe { (*s).inner.step(dt, pressure_iters); }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_smoke_extract_mesh(
    s: *const DmSmokeGrid,
    scene: *mut DmScene,
    iso_threshold: f32,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
) -> u64 {
    catch_ffi_panic("dm_smoke_extract_mesh", FfiFallback::ffi_fallback(), || {
    if s.is_null() || scene.is_null() { return DM_INVALID_MESH_ID; }
    let mesh = unsafe { (*s).inner.extract_isosurface_mesh(iso_threshold, [min_x, min_y, min_z], [max_x, max_y, max_z]) };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

pub struct DmGreasePencil {
    pub inner: dittomesh_core::GreasePencilObject,
}

#[unsafe(no_mangle)]
pub extern "C" fn dm_gp_create() -> *mut DmGreasePencil {
    catch_ffi_panic("dm_gp_create", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmGreasePencil { inner: dittomesh_core::GreasePencilObject::new("GPencil") }))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gp_destroy(gp: *mut DmGreasePencil) {
    catch_ffi_panic("dm_gp_destroy", FfiFallback::ffi_fallback(), || {
    if !gp.is_null() { unsafe { drop(Box::from_raw(gp)); } }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gp_add_stroke(
    gp: *mut DmGreasePencil,
    frame_number: i32,
    pts_xyzp: *const f32,
    point_count: u32,
    line_width: f32,
    cyclic: u32,
    r: f32, g: f32, b: f32, a: f32,
) -> i32 {
    catch_ffi_panic("dm_gp_add_stroke", FfiFallback::ffi_fallback(), || {
    if gp.is_null() || pts_xyzp.is_null() || point_count < 2 { return 0; }
    let obj = unsafe { &mut (*gp).inner };
    if obj.layers.is_empty() { obj.add_layer("Lines"); }
    let raw = unsafe { slice::from_raw_parts(pts_xyzp, point_count as usize * 4) };
    let mut st = dittomesh_core::GpStroke::new(line_width, cyclic != 0);
    for c in raw.chunks_exact(4) {
        st.push([c[0], c[1], c[2]], c[3], [r, g, b, a]);
    }
    obj.layers[0].ensure_frame(frame_number).strokes.push(st);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_gp_to_render_mesh(
    gp: *const DmGreasePencil,
    scene: *mut DmScene,
    frame_number: i32,
    cam_x: f32, cam_y: f32, cam_z: f32,
) -> u64 {
    catch_ffi_panic("dm_gp_to_render_mesh", FfiFallback::ffi_fallback(), || {
    if gp.is_null() || scene.is_null() { return DM_INVALID_MESH_ID; }
    let mesh = unsafe { (*gp).inner.to_render_mesh(frame_number, [cam_x, cam_y, cam_z]) };
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

// ============================================================================
// Frontend Viewport Engine (Multi-Object Raycast, Zero-Copy Edit Overlay,
// Interactive Gizmo Drag Session & Screen-Space Box/Circle/Lasso Picking)
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmSceneRayHit {
    pub mesh_id: u64,
    pub hit: DmRayHit,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmEditOverlayView {
    pub edge_pairs: *const u32,
    pub edge_flags: *const u8,
    pub edge_count: u32,
    pub _pad0: u32,
    pub vert_select_words: *const u64,
    pub vert_select_word_count: u32,
    pub face_select_word_count: u32,
    pub face_select_words: *const u64,
    pub uv0_xy: *const f32,
    pub color0_rgba: *const f32,
    pub sculpt_mask: *const f32,
    pub face_set: *const i32,
    pub vertex_count: u32,
    pub face_count: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_mesh_ids(scene: *const DmScene, out_ids: *mut u64, max_count: u32) -> u32 {
    catch_ffi_panic("dm_scene_mesh_ids", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_ids.is_null() || max_count == 0 { return 0; }
    let ids = unsafe { (*scene).inner.mesh_ids() };
    let n = ids.len().min(max_count as usize);
    unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, n); }
    n as u32
})
}

/// Draws the meshes with or without the colours of their vertices. Only what is drawn changes. Costs nothing while the
/// answer stays the same, so it can be called for every frame, which also covers meshes that are new.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_show_vertex_colors(scene: *mut DmScene, shown: u32) {
    catch_ffi_panic("dm_scene_show_vertex_colors", (), || {
    if scene.is_null() { return; }
    for mesh in (unsafe { &mut (*scene).inner }).meshes.values_mut() {
        mesh.show_colors(shown != 0);
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_duplicate_mesh(scene: *mut DmScene, mesh_id: u64) -> u64 {
    catch_ffi_panic("dm_scene_duplicate_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DM_INVALID_MESH_ID; }
    unsafe { (*scene).inner.duplicate_mesh(mesh_id).unwrap_or(DM_INVALID_MESH_ID) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_transform(scene: *mut DmScene, mesh_id: u64, mat4: *const f32) -> i32 {
    catch_ffi_panic("dm_mesh_set_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || mat4.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let m = unsafe { slice::from_raw_parts(mat4, 16) };
    if !m.iter().all(|v| v.is_finite()) { return 0; }
    mesh.transform.copy_from_slice(m);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_transform(scene: *const DmScene, mesh_id: u64, out_mat4: *mut f32) -> i32 {
    catch_ffi_panic("dm_mesh_get_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_mat4.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    unsafe { std::ptr::copy_nonoverlapping(mesh.transform.as_ptr(), out_mat4, 16); }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_visible(scene: *mut DmScene, mesh_id: u64, visible: u32) -> i32 {
    catch_ffi_panic("dm_mesh_set_visible", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.visible = visible != 0;
    1
})
}

/// Whether the mesh is shown. 0 for one that is hidden or missing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_visible(scene: *const DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_get_visible", FfiFallback::ffi_fallback(), || {
    i32::from((unsafe { scene.as_ref() }).and_then(|scene| scene.inner.get(mesh_id)).is_some_and(|mesh| mesh.visible))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_raycast(
    scene: *mut DmScene,
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    t_max: f32,
) -> DmSceneRayHit {
    catch_ffi_panic("dm_scene_raycast", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return DmSceneRayHit::default(); }
    let Some(sh) = (unsafe { (*scene).inner.raycast_scene([ox, oy, oz], [dx, dy, dz], t_max) }) else {
        return DmSceneRayHit::default();
    };
    DmSceneRayHit {
        mesh_id: sh.mesh_id,
        hit: DmRayHit {
            t: sh.hit.t,
            u: sh.hit.u,
            v: sh.hit.v,
            tri_index: sh.hit.tri_index,
            face_index: sh.hit.face_index,
            hit: 1,
            pos_x: sh.hit.position[0],
            pos_y: sh.hit.position[1],
            pos_z: sh.hit.position[2],
            norm_x: sh.hit.normal[0],
            norm_y: sh.hit.normal[1],
            norm_z: sh.hit.normal[2],
        },
    }
})
}

/// The visible meshes that a ray meets, at most `max`, front to back: their ids into `out_ids`, and how far along the ray each
/// begins into `out_t`. Returns how many there are.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_scene_raycast_all(
    scene: *mut DmScene,
    ox: f32, oy: f32, oz: f32,
    dx: f32, dy: f32, dz: f32,
    t_max: f32,
    out_ids: *mut u64,
    out_t: *mut f32,
    max: u32,
) -> u32 {
    catch_ffi_panic("dm_scene_raycast_all", 0, || {
    if scene.is_null() || out_ids.is_null() || out_t.is_null() { return 0; }
    let hits = dittomesh_core::raycast_scene_all(unsafe { &mut (*scene).inner }, [ox, oy, oz], [dx, dy, dz], t_max);
    let count = hits.len().min(max as usize);
    for (i, hit) in hits[..count].iter().enumerate() {
        unsafe {
            *out_ids.add(i) = hit.mesh_id;
            *out_t.add(i) = hit.hit.t;
        }
    }
    count as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_sync_edit_overlay(
    scene: *mut DmScene,
    mesh_id: u64,
    out_view: *mut DmEditOverlayView,
) -> i32 {
    catch_ffi_panic("dm_mesh_sync_edit_overlay", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_view.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut overlay = std::mem::take(&mut mesh.edit_overlay);
    overlay.sync(mesh);
    mesh.edit_overlay = overlay;

    let vc = mesh.geom.vertex_count();
    let fc = mesh.topo.as_ref().map(|t| t.face_alive.len()).unwrap_or(mesh.geom.tri_count());
    let vs_words = mesh.attrs.vert_select.as_words();
    let fs_words = mesh.attrs.face_select.as_words();
    let uv_ptr = mesh.attrs.uv0_vertex().filter(|s| s.len() == vc).map_or(std::ptr::null(), |s| s.as_ptr().cast::<f32>());
    let col_ptr = mesh.attrs.color0_vertex().filter(|s| s.len() == vc).map_or(std::ptr::null(), |s| s.as_ptr().cast::<f32>());
    let mask_ptr = mesh.attrs.sculpt_mask().filter(|s| s.len() == vc).map_or(std::ptr::null(), |s| s.as_ptr());
    let fset_ptr = mesh.attrs.get_i32(AttrDomain::Face, dittomesh_core::attr::semantic::FACE_SET).map_or(std::ptr::null(), |s| s.as_ptr());

    unsafe {
        *out_view = DmEditOverlayView {
            edge_pairs: mesh.edit_overlay.edge_pairs.as_ptr(),
            edge_flags: mesh.edit_overlay.edge_flags.as_ptr(),
            edge_count: mesh.edit_overlay.edge_flags.len() as u32,
            _pad0: 0,
            vert_select_words: vs_words.as_ptr(),
            vert_select_word_count: vs_words.len() as u32,
            face_select_word_count: fs_words.len() as u32,
            face_select_words: fs_words.as_ptr(),
            uv0_xy: uv_ptr,
            color0_rgba: col_ptr,
            sculpt_mask: mask_ptr,
            face_set: fset_ptr,
            vertex_count: vc as u32,
            face_count: fc as u32,
        };
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_begin_transform(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_edit_begin_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut sess = std::mem::take(&mut mesh.transform_session);
    let cnt = sess.begin(mesh);
    mesh.transform_session = sess;
    cnt
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_update_transform(scene: *mut DmScene, mesh_id: u64, delta_mat4: *const f32) -> u32 {
    catch_ffi_panic("dm_edit_update_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || delta_mat4.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut m = [0.0f32; 16];
    m.copy_from_slice(unsafe { slice::from_raw_parts(delta_mat4, 16) });
    let mut sess = std::mem::take(&mut mesh.transform_session);
    let cnt = sess.update(mesh, &m);
    mesh.transform_session = sess;
    cnt
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_end_transform(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_edit_end_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut sess = std::mem::take(&mut mesh.transform_session);
    let ok = sess.end(mesh);
    mesh.transform_session = sess;
    i32::from(ok)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_cancel_transform(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_edit_cancel_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut sess = std::mem::take(&mut mesh.transform_session);
    let ok = sess.cancel(mesh);
    mesh.transform_session = sess;
    i32::from(ok)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_box_ndc(
    scene: *mut DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    domain: u32,
    min_x: f32, min_y: f32,
    max_x: f32, max_y: f32,
    op_mode: u32,
    xray: u32,
) -> u32 {
    catch_ffi_panic("dm_select_box_ndc", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || view_proj16.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    dittomesh_core::select_in_screen_box(
        mesh,
        &vp,
        dittomesh_core::SelectionDomain::from_u32(domain),
        [min_x, min_y],
        [max_x, max_y],
        dittomesh_core::SelectOpMode::from_u32(op_mode),
        xray != 0,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_circle_ndc(
    scene: *mut DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    domain: u32,
    cx: f32, cy: f32,
    radius_ndc: f32,
    aspect: f32,
    op_mode: u32,
    xray: u32,
) -> u32 {
    catch_ffi_panic("dm_select_circle_ndc", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || view_proj16.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    dittomesh_core::select_in_screen_circle(
        mesh,
        &vp,
        dittomesh_core::SelectionDomain::from_u32(domain),
        [cx, cy],
        radius_ndc,
        aspect,
        dittomesh_core::SelectOpMode::from_u32(op_mode),
        xray != 0,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_select_lasso_ndc(
    scene: *mut DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    domain: u32,
    poly_xy: *const f32,
    point_count: u32,
    op_mode: u32,
    xray: u32,
) -> u32 {
    catch_ffi_panic("dm_select_lasso_ndc", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || view_proj16.is_null() || poly_xy.is_null() || point_count < 3 { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    let raw = unsafe { slice::from_raw_parts(poly_xy, point_count as usize * 2) };
    let poly: Vec<[f32; 2]> = raw.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    dittomesh_core::select_in_screen_lasso(
        mesh,
        &vp,
        dittomesh_core::SelectionDomain::from_u32(domain),
        &poly,
        dittomesh_core::SelectOpMode::from_u32(op_mode),
        xray != 0,
    )
})
}

// ============================================================================
// Frontend Gap-Closure APIs:
// Diagnostics, Seam-Split Surface Render View, Seam-Clean 2D UV Overlay,
// Fast Native PNG Decode, Skeleton Introspection & NLA Bone Playback,
// Mesh Metadata/Bounds/Audit/Undo/Element Picking, Modifier Stack,
// Material Stack Frontend Bridge, and Multi-Object `.d3d` Scene Archive
// ============================================================================

/// Returns the UTF-8 byte length of the last error on the calling thread (`0` if none).
#[unsafe(no_mangle)]
pub extern "C" fn dm_last_error_len() -> u32 {
    catch_ffi_panic("dm_last_error_len", FfiFallback::ffi_fallback(), || {
    LAST_ERROR.with(|e| e.borrow().len() as u32)
})
}

/// Copies the thread-local last error message (NUL-terminated) into `out_utf8`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_last_error_copy(out_utf8: *mut u8, cap: u32) -> u32 {
    catch_ffi_panic("dm_last_error_copy", FfiFallback::ffi_fallback(), || {
    LAST_ERROR.with(|e| unsafe { copy_utf8_to_c(&e.borrow(), out_utf8, cap) })
})
}

/// Zero-copy seam-split 48-byte GPU render view preserving exact corner UVs & per-triangle material slots.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmSurfaceRenderView {
    pub moonshine_vertices: *const MoonshineVertex48,
    pub tri_indices: *const u32,
    pub tri_material_slots: *const u32,
    pub vertex_count: u32,
    pub tri_count: u32,
    pub material_count: u32,
    pub _pad0: u32,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    pub geometry_generation: u64,
    pub topology_generation: u64,
    pub attribute_generation: u64,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_sync_surface_render_view(
    scene: *mut DmScene,
    mesh_id: u64,
    out_view: *mut DmSurfaceRenderView,
) -> i32 {
    catch_ffi_panic("dm_mesh_sync_surface_render_view", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_view.is_null() { return 0; }
    unsafe { (*scene).inner.refresh_modifier_targets(mesh_id, false) };
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut cache = std::mem::take(&mut mesh.surface_cache);
    cache.sync_with_modifiers(mesh);
    mesh.clear_gpu_dirty_ranges();
    mesh.surface_cache = cache;
    let sc = &mesh.surface_cache;
    let mod_salt = mesh.modifiers.revision;
    unsafe {
        *out_view = DmSurfaceRenderView {
            moonshine_vertices: sc.vertices.as_ptr(),
            tri_indices: sc.tri_indices.as_ptr(),
            tri_material_slots: sc.tri_material_slots.as_ptr(),
            vertex_count: sc.vertices.len() as u32,
            tri_count: (sc.tri_indices.len() / 3) as u32,
            material_count: mesh.material_names.len() as u32,
            _pad0: 0,
            bounds_min: sc.bounds_min,
            bounds_max: sc.bounds_max,
            geometry_generation: mesh.dirty.geometry_generation ^ mod_salt.rotate_left(29),
            topology_generation: mesh.dirty.topology_generation ^ mod_salt.rotate_left(13),
            attribute_generation: mesh.dirty.attribute_generation,
        };
    }
    1
})
}

/// What brings a renderer's copy of a mesh up to date, see [`dittomesh_core::surface_upload::SurfaceUpload`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmMeshUpload {
    pub vertices: *const MoonshineVertex48,
    pub indices: *const u32,
    pub runs: *const dittomesh_core::surface_upload::MaterialRun,
    pub vertex_ranges: *const DirtyRange,
    pub index_ranges: *const DirtyRange,
    pub state: u64,
    pub vertex_count: u32,
    pub index_count: u32,
    pub run_count: u32,
    pub vertex_range_count: u32,
    pub index_range_count: u32,
    pub mode: u32,
}

/// Brings the mesh's render copy up to date and tells what to send to buffers that are in `held_state`, `0` for new
/// ones. Only one reader may take a mesh's changes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_take_upload(
    scene: *mut DmScene,
    mesh_id: u64,
    held_state: u64,
    out_upload: *mut DmMeshUpload,
) -> i32 {
    catch_ffi_panic("dm_mesh_take_upload", FfiFallback::ffi_fallback(), || {
        if scene.is_null() || out_upload.is_null() {
            return 0;
        }
        unsafe { (*scene).inner.refresh_modifier_targets(mesh_id, false) };
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0 };
        mesh.take_surface_upload(held_state);
        let (upload, surface) = (mesh.surface_upload(), &mesh.surface_cache);
        let view = DmMeshUpload {
            vertices: surface.vertices.as_ptr(),
            indices: upload.indices(surface).map_or(std::ptr::null(), <[u32]>::as_ptr),
            runs: upload.runs.as_ptr(),
            vertex_ranges: upload.vertex_ranges.as_ptr(),
            index_ranges: upload.index_ranges.as_ptr(),
            state: upload.state,
            vertex_count: surface.vertices.len() as u32,
            index_count: surface.tri_indices.len() as u32,
            run_count: upload.runs.len() as u32,
            vertex_range_count: upload.vertex_ranges.len() as u32,
            index_range_count: upload.index_ranges.len() as u32,
            mode: upload.mode as u32,
        };
        unsafe { *out_upload = view };
        1
    })
}

/// Consumes coalesced render-vertex dirty ranges from `SurfaceRenderCache` for partial GPU VBO upload.
/// Returns `-1` when a full VBO upload is required, `0` when clean, or `count > 0` written to `out_ranges`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_surface_consume_dirty_ranges(
    scene: *mut DmScene,
    mesh_id: u64,
    out_ranges: *mut DirtyRange,
    max_ranges: u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_surface_consume_dirty_ranges", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return -1; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return -1; };
    let sc = &mut mesh.surface_cache;
    if sc.dirty_render_full {
        sc.dirty_render_full = false;
        sc.dirty_render_ranges.clear();
        return -1;
    }
    if sc.dirty_render_ranges.is_empty() {
        return 0;
    }
    if out_ranges.is_null() || max_ranges == 0 {
        sc.dirty_render_ranges.clear();
        return -1;
    }
    let max_r = max_ranges as usize;
    if sc.dirty_render_ranges.len() > max_r {
        // Greedily merge the closest adjacent dirty ranges until within `max_ranges` instead of
        // unnecessarily falling back to a full VBO upload when boundary normals scatter tiny ranges.
        dittomesh_core::dirty::DirtyTracker::coalesce_ranges(&mut sc.dirty_render_ranges);
        while sc.dirty_render_ranges.len() > max_r {
            let mut best_i = 0usize;
            let mut best_gap = u32::MAX;
            for i in 0..(sc.dirty_render_ranges.len() - 1) {
                let gap = sc.dirty_render_ranges[i + 1]
                    .start
                    .saturating_sub(sc.dirty_render_ranges[i].end());
                if gap < best_gap {
                    best_gap = gap;
                    best_i = i;
                }
            }
            let next = sc.dirty_render_ranges.remove(best_i + 1);
            let cur = &mut sc.dirty_render_ranges[best_i];
            cur.count = next.end().max(cur.end()) - cur.start;
        }
        let merged_total: usize = sc.dirty_render_ranges.iter().map(|r| r.count as usize).sum();
        if merged_total >= sc.vertices.len() / 2 {
            sc.dirty_render_ranges.clear();
            return -1;
        }
    }
    let count = sc.dirty_render_ranges.len();
    for (i, r) in sc.dirty_render_ranges.iter().enumerate() {
        unsafe {
            *out_ranges.add(i) = DirtyRange { start: r.start, count: r.count };
        }
    }
    sc.dirty_render_ranges.clear();
    count as i32
})
}

/// Zero-copy seam-clean 2D UV wireframe overlay (`uv_edge_pairs` holds `[u0, v0, u1, v1]` per segment).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DmUvOverlayView {
    pub uv_edge_pairs: *const f32,
    pub uv_edge_flags: *const u8,
    pub edge_count: u32,
    pub _pad0: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_has_uvs(scene: *const DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_has_uvs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return 0;
    };
    if mesh.has_uvs() { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_sync_uv_overlay(
    scene: *mut DmScene,
    mesh_id: u64,
    out_view: *mut DmUvOverlayView,
) -> i32 {
    catch_ffi_panic("dm_mesh_sync_uv_overlay", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_view.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut uv_ov = std::mem::take(&mut mesh.uv_overlay);
    uv_ov.sync(mesh);
    mesh.uv_overlay = uv_ov;
    unsafe {
        *out_view = DmUvOverlayView {
            uv_edge_pairs: mesh.uv_overlay.uv_edge_pairs.as_ptr(),
            uv_edge_flags: mesh.uv_overlay.uv_edge_flags.as_ptr(),
            edge_count: mesh.uv_overlay.uv_edge_flags.len() as u32,
            _pad0: 0,
        };
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_material_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_mesh_material_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.material_names.len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_material_name(
    scene: *const DmScene,
    mesh_id: u64,
    slot_idx: u32,
    out_utf8: *mut u8,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_material_name", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(name) = mesh.material_names.get(slot_idx as usize) else { return 0; };
    unsafe { copy_utf8_to_c(name, out_utf8, cap) }
})
}

/// Whether a material slot shows only the fronts of its faces.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_material_hides_backs(scene: *const DmScene, mesh_id: u64, slot_idx: u32) -> u32 {
    catch_ffi_panic("dm_mesh_material_hides_backs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    u32::from(mesh.hidden_backs.contains(slot_idx))
})
}

/// Rays pass through hidden backs too. Between `dm_mesh_begin_edit` and `dm_mesh_end_edit` this can be undone. Returns
/// whether it changed anything.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_material_hides_backs(scene: *mut DmScene, mesh_id: u64, slot_idx: u32, hides: u32) -> u32 {
    catch_ffi_panic("dm_mesh_set_material_hides_backs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    u32::from(mesh.hidden_backs.set(slot_idx, hides != 0))
})
}

/// What the file that a mesh was read from says about the material of a slot, as [`DmImportedMaterial`]. Returns 0 if it
/// says nothing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_imported_material(scene: *const DmScene, mesh_id: u64, slot_idx: u32, out: *mut DmImportedMaterial) -> u32 {
    catch_ffi_panic("dm_mesh_imported_material", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(material) = mesh.imported_materials.slot(slot_idx as usize) else { return 0; };
    let picture = |at: Option<u32>| at.map_or(-1, |at| at as i32);
    let material = DmImportedMaterial {
        base_color: material.base_color,
        metallic: material.metallic,
        roughness: material.roughness,
        emissive: material.emissive,
        normal_scale: material.normal_scale,
        occlusion_strength: material.occlusion_strength,
        opaque: u32::from(material.opaque),
        base_picture: picture(material.base_picture),
        metal_rough_picture: picture(material.metal_rough_picture),
        occlusion_picture: picture(material.occlusion_picture),
        normal_picture: picture(material.normal_picture),
        emissive_picture: picture(material.emissive_picture),
    };
    unsafe { *out = material; }
    1
})
}

/// A picture that lies in the file a mesh was read from, by its number in [`DmImportedMaterial`], as the file has it: a PNG,
/// JPEG or WebP file. Null if there is none. The bytes stay until `dm_mesh_forget_imported_materials`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_imported_picture(scene: *const DmScene, mesh_id: u64, picture: u32, out_len: *mut usize) -> *const u8 {
    catch_ffi_panic("dm_mesh_imported_picture", std::ptr::null(), || {
    if scene.is_null() || out_len.is_null() { return std::ptr::null(); }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return std::ptr::null(); };
    let Some(picture) = mesh.imported_materials.pictures.get(picture as usize) else { return std::ptr::null(); };
    unsafe { *out_len = picture.bytes.len(); }
    picture.bytes.as_ptr()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_imported_picture_name(scene: *const DmScene, mesh_id: u64, picture: u32, out_utf8: *mut u8, cap: u32) -> u32 {
    catch_ffi_panic("dm_mesh_imported_picture_name", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(picture) = mesh.imported_materials.pictures.get(picture as usize) else { return 0; };
    unsafe { copy_utf8_to_c(&picture.name, out_utf8, cap) }
})
}

/// Lets go of the materials and pictures of the file, once they have been read. Meshes of one file share the pictures, so
/// their memory is free when the last mesh has let go.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_forget_imported_materials(scene: *mut DmScene, mesh_id: u64) {
    catch_ffi_panic("dm_mesh_forget_imported_materials", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return; }
    if let Some(mesh) = unsafe { (*scene).inner.get_mut(mesh_id) } {
        mesh.imported_materials = Default::default();
    }
})
}

// --- Fast Native 8-bit & 16-bit PNG Decode ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_image_decode_png_rgba8(
    png_bytes: *const u8,
    png_len: usize,
    out_width: *mut u32,
    out_height: *mut u32,
    out_byte_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_image_decode_png_rgba8", FfiFallback::ffi_fallback(), || {
    if png_bytes.is_null() || png_len == 0 {
        set_last_error("dm_image_decode_png_rgba8: empty input");
        return std::ptr::null_mut();
    }
    let sl = unsafe { slice::from_raw_parts(png_bytes, png_len) };
    let tex = match dittomesh_core::image_io::decode_png(sl, false) {
        Ok(t) => { clear_last_error(); t }
        Err(e) => { set_last_error(format!("PNG decode failed: {e}")); return std::ptr::null_mut(); }
    };
    if !out_width.is_null() { unsafe { *out_width = tex.width; } }
    if !out_height.is_null() { unsafe { *out_height = tex.height; } }
    let rgba8 = tex.pack_rgba8_dithered(false, false);
    into_boxed_c_bytes(rgba8, out_byte_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_image_decode_png_rgba32f(
    png_bytes: *const u8,
    png_len: usize,
    srgb_to_linear: u32,
    out_width: *mut u32,
    out_height: *mut u32,
    out_float_len: *mut usize,
) -> *mut f32 {
    catch_ffi_panic("dm_image_decode_png_rgba32f", FfiFallback::ffi_fallback(), || {
    if png_bytes.is_null() || png_len == 0 {
        set_last_error("dm_image_decode_png_rgba32f: empty input");
        return std::ptr::null_mut();
    }
    let sl = unsafe { slice::from_raw_parts(png_bytes, png_len) };
    let tex = match dittomesh_core::image_io::decode_png(sl, srgb_to_linear != 0) {
        Ok(t) => { clear_last_error(); t }
        Err(e) => { set_last_error(format!("PNG decode failed: {e}")); return std::ptr::null_mut(); }
    };
    if !out_width.is_null() { unsafe { *out_width = tex.width; } }
    if !out_height.is_null() { unsafe { *out_height = tex.height; } }
    let boxed = tex.data.as_flattened().to_vec().into_boxed_slice();
    let flen = boxed.len();
    if !out_float_len.is_null() { unsafe { *out_float_len = flen; } }
    Box::into_raw(boxed) as *mut f32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_floats_free(ptr: *mut f32, float_len: usize) {
    catch_ffi_panic("dm_floats_free", FfiFallback::ffi_fallback(), || {
    if !ptr.is_null() && float_len > 0 {
        unsafe {
            let sl = std::ptr::slice_from_raw_parts_mut(ptr, float_len);
            drop(Box::from_raw(sl));
        }
    }
})
}

// --- Mesh Metadata, Bounds, Audit Stats, Undo Introspection, Element Picking & Edge Tags ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_name(
    scene: *const DmScene,
    mesh_id: u64,
    out_utf8: *mut u8,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_get_name", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    unsafe { copy_utf8_to_c(&mesh.name, out_utf8, cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_set_name(
    scene: *mut DmScene,
    mesh_id: u64,
    name_utf8: *const u8,
    name_len: usize,
) -> i32 {
    catch_ffi_panic("dm_mesh_set_name", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || name_utf8.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let Ok(s) = std::str::from_utf8(unsafe { slice::from_raw_parts(name_utf8, name_len) }) else { return 0; };
    mesh.name = s.to_string();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_get_bounds(
    scene: *const DmScene,
    mesh_id: u64,
    out_min3: *mut f32,
    out_max3: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_mesh_get_bounds", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_min3.is_null() || out_max3.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let (mn, mx) = mesh.local_bounds();
    unsafe {
        std::ptr::copy_nonoverlapping(mn.as_ptr(), out_min3, 3);
        std::ptr::copy_nonoverlapping(mx.as_ptr(), out_max3, 3);
    }
    1
})
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmMeshStats {
    pub vertex_count: u32,
    pub edge_count: u32,
    pub face_count: u32,
    pub tri_count: u32,
    pub boundary_edges: u32,
    pub non_manifold_edges: u32,
    pub degenerate_tris: u32,
    pub is_watertight: u32,
    pub surface_area: f32,
    pub signed_volume: f32,
    pub material_count: u32,
    pub _pad0: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_audit_stats(
    scene: *const DmScene,
    mesh_id: u64,
    out_stats: *mut DmMeshStats,
) -> i32 {
    catch_ffi_panic("dm_mesh_audit_stats", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_stats.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let a = dittomesh_core::sculpt_layers::audit_mesh(&mesh.geom);
    let (ec, fc) = mesh
        .topo
        .as_ref()
        .map(|t| (t.live_edge_count() as u32, t.live_face_count() as u32))
        .unwrap_or_else(|| (mesh.geom.polygon_edges().len() as u32, mesh.geom.polygon_faces().len() as u32));
    unsafe {
        *out_stats = DmMeshStats {
            vertex_count: a.vertex_count,
            edge_count: ec,
            face_count: fc,
            tri_count: a.tri_count,
            boundary_edges: a.boundary_edges,
            non_manifold_edges: a.non_manifold_edges,
            degenerate_tris: a.degenerate_tris,
            is_watertight: u32::from(a.is_watertight),
            surface_area: a.surface_area,
            signed_volume: a.signed_volume,
            material_count: mesh.material_names.len() as u32,
            _pad0: 0,
        };
    }
    1
})
}

/// One-click 3D-Print Manifold Repair (`D3D-39`): merges duplicate vertices within `weld_eps`,
/// deletes loose geometry, fills open boundary holes (up to 64 sides), and recalculates outward normals.
/// Returns `1` if the repaired mesh is watertight (`boundary_edges == 0 && non_manifold_edges == 0`), else `0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_repair_manifold(scene: *mut DmScene, mesh_id: u64, weld_eps: f32) -> i32 {
    catch_ffi_panic("dm_mesh_repair_manifold", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let eps = weld_eps.clamp(1e-6, 0.1);
    mesh.merge_vertices_by_distance(eps);
    mesh.delete_loose();
    mesh.fill_holes(64);
    mesh.recalculate_normals_outside();
    i32::from(dittomesh_core::sculpt_layers::audit_mesh(&mesh.geom).is_watertight)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_undo_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_mesh_undo_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    unsafe { (*scene).inner.get(mesh_id).map_or(0, |m| m.undo.undo_len() as u32) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_redo_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_mesh_redo_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    unsafe { (*scene).inner.get(mesh_id).map_or(0, |m| m.undo.redo_len() as u32) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_undo_label(
    scene: *const DmScene,
    mesh_id: u64,
    idx: u32,
    out_utf8: *mut u8,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_undo_label", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(label) = mesh.undo.undo_label(idx as usize) else { return 0; };
    unsafe { copy_utf8_to_c(label, out_utf8, cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_redo_label(
    scene: *const DmScene,
    mesh_id: u64,
    idx: u32,
    out_utf8: *mut u8,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_redo_label", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(label) = mesh.undo.redo_label(idx as usize) else { return 0; };
    unsafe { copy_utf8_to_c(label, out_utf8, cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_clear_undo(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_clear_undo", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.undo.clear();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_pick_vertex_ndc(
    scene: *const DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    ndc_x: f32,
    ndc_y: f32,
    max_ndc_dist: f32,
) -> u32 {
    catch_ffi_panic("dm_mesh_pick_vertex_ndc", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || view_proj16.is_null() { return DM_NO_HIT; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return DM_NO_HIT; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    dittomesh_core::pick_vertex_ndc(mesh, &vp, ndc_x, ndc_y, max_ndc_dist)
        .map_or(DM_NO_HIT, |(v, _)| v)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_pick_edge_ndc(
    scene: *mut DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    ndc_x: f32,
    ndc_y: f32,
    max_ndc_dist: f32,
) -> u32 {
    catch_ffi_panic("dm_mesh_pick_edge_ndc", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || view_proj16.is_null() { return DM_NO_HIT; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return DM_NO_HIT; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    dittomesh_core::pick_edge_ndc(mesh, &vp, ndc_x, ndc_y, max_ndc_dist)
        .map_or(DM_NO_HIT, |(e, _)| e)
})
}

/// All vertices, edges or faces under a place of the view, at most `max`, into `out_indices`: what shows there first, then what
/// the mesh covers, front to back. `reach` is in NDC as measured up and down, and `aspect` the view's width by its height.
/// Returns how many there are.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_elements_under_ndc(
    scene: *mut DmScene,
    mesh_id: u64,
    view_proj16: *const f32,
    domain: u32,
    ndc_x: f32,
    ndc_y: f32,
    reach: f32,
    aspect: f32,
    out_indices: *mut u32,
    max: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_elements_under_ndc", 0, || {
    if scene.is_null() || view_proj16.is_null() || out_indices.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut vp = [0.0f32; 16];
    vp.copy_from_slice(unsafe { slice::from_raw_parts(view_proj16, 16) });
    let domain = dittomesh_core::SelectionDomain::from_u32(domain);
    let found = dittomesh_core::elements_under_ndc(mesh, &vp, domain, [ndc_x, ndc_y], reach, aspect, max as usize);
    unsafe { std::ptr::copy_nonoverlapping(found.as_ptr(), out_indices, found.len()) };
    found.len() as u32
})
}

/// The two vertices of an edge, by the id that picking returns, and whether it is selected.
/// Returns 0 if the mesh has no such edge. Either output may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_edge(
    scene: *const DmScene,
    mesh_id: u64,
    edge_id: u32,
    out_vertices2: *mut u32,
    out_selected: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_edge", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let edge = edge_id as usize;
    let Some(topo) = mesh.topo.as_ref().filter(|t| edge < t.total_edge_slots() && t.edge_alive.get(edge)) else { return 0; };
    if !out_vertices2.is_null() {
        unsafe { std::ptr::copy_nonoverlapping([topo.edge_v0[edge], topo.edge_v1[edge]].as_ptr(), out_vertices2, 2); }
    }
    if !out_selected.is_null() {
        unsafe { *out_selected = u32::from(mesh.attrs.edge_select.get(edge)); }
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_project_box(scene: *mut DmScene, mesh_id: u64, scale: f32) -> i32 {
    catch_ffi_panic("dm_uv_project_box", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_project_box(scale);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_project_cylindrical(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_uv_project_cylindrical", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_project_cylindrical();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_project_spherical(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_uv_project_spherical", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_project_spherical();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_reset(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_uv_reset", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_reset() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_mark_selected_seams(scene: *mut DmScene, mesh_id: u64, seam: i32) -> u32 {
    catch_ffi_panic("dm_uv_mark_selected_seams", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_mark_selected_edges_seam(seam != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_select_island_at(scene: *mut DmScene, mesh_id: u64, u: f32, v: f32, additive: i32) -> u32 {
    catch_ffi_panic("dm_uv_select_island_at", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_select_island_at(u, v, additive != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_select_box(scene: *mut DmScene, mesh_id: u64, min_u: f32, min_v: f32, max_u: f32, max_v: f32, op: u32) -> u32 {
    catch_ffi_panic("dm_uv_select_box", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_select_box(min_u, min_v, max_u, max_v, op)
})
}

/// Selects the vertices, edges or faces that a box in the UV view covers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_select_elements_box(
    scene: *mut DmScene,
    mesh_id: u64,
    domain: u32,
    min_u: f32,
    min_v: f32,
    max_u: f32,
    max_v: f32,
    op: u32,
) -> u32 {
    catch_ffi_panic("dm_uv_select_elements_box", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let domain = dittomesh_core::SelectionDomain::from_u32(domain);
    mesh.uv_select_elements_in_box(domain, [min_u, min_v], [max_u, max_v], dittomesh_core::SelectOpMode::from_u32(op))
})
}

/// Selects the UV island at a point, as vertices, edges or faces.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_select_island_elements(
    scene: *mut DmScene,
    mesh_id: u64,
    domain: u32,
    u: f32,
    v: f32,
    toggle: i32,
) -> u32 {
    catch_ffi_panic("dm_uv_select_island_elements", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_select_island_elements(dittomesh_core::SelectionDomain::from_u32(domain), u, v, toggle != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_transform_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    du: f32,
    dv: f32,
    rot_rad: f32,
    scale_u: f32,
    scale_v: f32,
    record_undo: i32,
) -> u32 {
    catch_ffi_panic("dm_uv_transform_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_transform_selected(du, dv, rot_rad, scale_u, scale_v, record_undo != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_orient_selected(scene: *mut DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_uv_orient_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.uv_orient_selected()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_set_edge_seam(
    scene: *mut DmScene,
    mesh_id: u64,
    edge_id: u32,
    seam: u32,
) -> i32 {
    catch_ffi_panic("dm_edit_set_edge_seam", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.ensure_topology();
    let ec = mesh.topo.as_ref().map_or(0, |t| t.total_edge_slots());
    if (edge_id as usize) >= ec { return 0; }
    mesh.push_undo_snapshot("Toggle Seam");
    mesh.attrs.edge_seam.resize(ec, false);
    mesh.attrs.edge_seam.set(edge_id as usize, seam != 0);
    mesh.dirty.attribute_generation += 1;
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_set_edge_sharp(
    scene: *mut DmScene,
    mesh_id: u64,
    edge_id: u32,
    sharp: u32,
) -> i32 {
    catch_ffi_panic("dm_edit_set_edge_sharp", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.ensure_topology();
    let ec = mesh.topo.as_ref().map_or(0, |t| t.total_edge_slots());
    if (edge_id as usize) >= ec { return 0; }
    mesh.push_undo_snapshot("Toggle Sharp Edge");
    mesh.attrs.edge_sharp.resize(ec, false);
    mesh.attrs.edge_sharp.set(edge_id as usize, sharp != 0);
    mesh.dirty.attribute_generation += 1;
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_set_edge_crease(
    scene: *mut DmScene,
    mesh_id: u64,
    edge_id: u32,
    crease: f32,
) -> i32 {
    catch_ffi_panic("dm_edit_set_edge_crease", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || !crease.is_finite() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.ensure_topology();
    let ec = mesh.topo.as_ref().map_or(0, |t| t.total_edge_slots());
    if (edge_id as usize) >= ec { return 0; }
    mesh.push_undo_snapshot("Set Edge Crease");
    let mut vals = mesh
        .attrs
        .get_f32(AttrDomain::Edge, dittomesh_core::semantic::EDGE_CREASE)
        .map(|s| s.to_vec())
        .unwrap_or_else(|| vec![0.0f32; ec]);
    vals.resize(ec, 0.0);
    vals[edge_id as usize] = crease.clamp(0.0, 1.0);
    mesh.attrs.set_column(AttrDomain::Edge, dittomesh_core::semantic::EDGE_CREASE, dittomesh_core::AttrColumn::F32(vals));
    mesh.dirty.attribute_generation += 1;
    1
})
}

// --- Skeleton Introspection & NLA Bone Playback ---

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DmBoneInfo {
    pub parent: i32,
    pub head: [f32; 3],
    pub tail: [f32; 3],
    pub roll: f32,
    pub pose_location: [f32; 3],
    pub pose_rotation: [f32; 4],
    pub pose_scale: [f32; 3],
    pub deform: u32,
    pub connected: u32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_bone_count(skel: *const DmSkeleton) -> u32 {
    catch_ffi_panic("dm_skeleton_bone_count", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    unsafe { (*skel).inner.bones.len() as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_get_bone_info(
    skel: *const DmSkeleton,
    bone_idx: u32,
    out_info: *mut DmBoneInfo,
) -> i32 {
    catch_ffi_panic("dm_skeleton_get_bone_info", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || out_info.is_null() { return 0; }
    let Some(b) = unsafe { &(*skel).inner }.bones.get(bone_idx as usize) else { return 0; };
    unsafe {
        *out_info = DmBoneInfo {
            parent: b.parent.map_or(-1, |p| p as i32),
            head: b.head,
            tail: b.tail,
            roll: b.roll,
            pose_location: b.pose_location,
            pose_rotation: b.pose_rotation,
            pose_scale: b.pose_scale,
            deform: u32::from(b.deform),
            connected: u32::from(b.connected),
        };
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_get_bone_name(
    skel: *const DmSkeleton,
    bone_idx: u32,
    out_utf8: *mut u8,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_skeleton_get_bone_name", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let Some(b) = unsafe { &(*skel).inner }.bones.get(bone_idx as usize) else { return 0; };
    unsafe { copy_utf8_to_c(&b.name, out_utf8, cap) }
})
}

/// How many clips a skeleton has.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_clip_count(skel: *const DmSkeleton) -> u32 {
    catch_ffi_panic("dm_skeleton_clip_count", FfiFallback::ffi_fallback(), || {
    unsafe { skel.as_ref() }.map_or(0, |skel| skel.inner.actions.len() as u32)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_get_clip_name(skel: *const DmSkeleton, clip: u32, out_utf8: *mut u8, cap: u32) -> u32 {
    catch_ffi_panic("dm_skeleton_get_clip_name", FfiFallback::ffi_fallback(), || {
    let Some(clip) = unsafe { skel.as_ref() }.and_then(|skel| skel.inner.actions.get(clip as usize)) else { return 0; };
    unsafe { copy_utf8_to_c(&clip.name, out_utf8, cap) }
})
}

/// The seconds from the start of a clip to its last key.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_get_clip_length(skel: *const DmSkeleton, clip: u32) -> f32 {
    catch_ffi_panic("dm_skeleton_get_clip_length", FfiFallback::ffi_fallback(), || {
    unsafe { skel.as_ref() }.and_then(|skel| skel.inner.actions.get(clip as usize)).map_or(0.0, |clip| clip.length())
})
}

/// Writes where the bones are at a moment of a clip, as the head and the tail of each. Returns how many bones there are.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_eval_clip_bones(
    skel: *const DmSkeleton, clip: u32, time: f32, out_heads_tails: *mut f32, max_bones: u32,
) -> u32 {
    catch_ffi_panic("dm_skeleton_eval_clip_bones", FfiFallback::ffi_fallback(), || {
    let Some(pose) = unsafe { skel.as_ref() }.and_then(|skel| skel.inner.clip_pose(clip as usize, time)) else { return 0; };
    if !out_heads_tails.is_null() {
        let out = unsafe { slice::from_raw_parts_mut(out_heads_tails, max_bones as usize * 6) };
        for (out, (head, tail)) in out.chunks_exact_mut(6).zip(pose.heads.iter().zip(&pose.tails)) {
            out[..3].copy_from_slice(head);
            out[3..].copy_from_slice(tail);
        }
    }
    pose.heads.len() as u32
})
}

/// Shows a mesh at a moment of a clip, until `dm_mesh_end_clip`. That is no edit: files, and the next edit, have the mesh as
/// it was before. The skeleton keeps its pose.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_show_clip(
    skel: *const DmSkeleton, scene: *mut DmScene, mesh_id: u64, clip: u32, time: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_show_clip", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let Some(pose) = unsafe { skel.as_ref() }.and_then(|skel| skel.inner.clip_pose(clip as usize, time)) else { return 0; };
    i32::from(mesh.show_clip(&pose))
})
}

/// Gives a mesh the shape back that it had before a clip was shown on it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_end_clip(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_mesh_end_clip", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.end_clip())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_set_bone_name(
    skel: *mut DmSkeleton,
    bone_idx: u32,
    name_utf8: *const u8,
    name_len: usize,
) -> i32 {
    catch_ffi_panic("dm_skeleton_set_bone_name", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || name_utf8.is_null() { return 0; }
    let Some(b) = unsafe { &mut (*skel).inner }.bones.get_mut(bone_idx as usize) else { return 0; };
    let Ok(s) = std::str::from_utf8(unsafe { slice::from_raw_parts(name_utf8, name_len) }) else { return 0; };
    b.name = s.to_string();
    1
})
}

/// Changes the rest of a bone so that, in the pose it has now, it goes from a head to a tail. The roll is that at rest.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_skeleton_place_bone(
    skel: *mut DmSkeleton, bone_id: u16,
    hx: f32, hy: f32, hz: f32, tx: f32, ty: f32, tz: f32, roll: f32,
) -> i32 {
    catch_ffi_panic("dm_skeleton_place_bone", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    i32::from(unsafe { &mut *skel }.inner.place_bone(bone_id, [hx, hy, hz], [tx, ty, tz], roll))
})
}

/// Makes the pose of a skeleton its rest. The meshes it moves take their shape as theirs with `dm_skin_capture_rest_pose`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_apply_pose(skel: *mut DmSkeleton) -> i32 {
    catch_ffi_panic("dm_skeleton_apply_pose", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    i32::from(unsafe { &mut *skel }.inner.apply_pose_as_rest())
})
}

/// Moves, turns and scales all bones of a skeleton at rest with a column-major matrix. They keep their pose. A mesh that is
/// moved with them keeps its own with `dm_skin_transform`. 0, with nothing changed, if the matrix flattens space.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_transform(skel: *mut DmSkeleton, mat4: *const f32) -> i32 {
    catch_ffi_panic("dm_skeleton_transform", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || mat4.is_null() { return 0; }
    let mut matrix = [0.0f32; 16];
    matrix.copy_from_slice(unsafe { slice::from_raw_parts(mat4, 16) });
    i32::from(unsafe { &mut *skel }.inner.transform(&matrix))
})
}

/// Tells a mesh that its bones were moved with it, by the matrix that its vertices were just moved with. Undo takes this back
/// as part of the edit that is open, so call it between `dm_mesh_begin_edit` and `dm_mesh_end_edit`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skin_transform(scene: *mut DmScene, mesh_id: u64, mat4: *const f32) -> i32 {
    catch_ffi_panic("dm_skin_transform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || mat4.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let mut matrix = [0.0f32; 16];
    matrix.copy_from_slice(unsafe { slice::from_raw_parts(mat4, 16) });
    i32::from(mesh.skin.transform(&matrix))
})
}

/// Takes a bone out of use. Its number stays, as the numbers of bones are places in a list, but it has no name, binding
/// gives it no weights and its children go to its parent. What it already moves follows that parent.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_retire_bone(skel: *mut DmSkeleton, bone_id: u16) -> i32 {
    catch_ffi_panic("dm_skeleton_retire_bone", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    i32::from(unsafe { &mut *skel }.inner.retire_bone(bone_id))
})
}

/// Writes the roll at rest of up to `max_bones` bones, in radians, and returns how many it wrote.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_get_rolls(skel: *const DmSkeleton, out_rolls: *mut f32, max_bones: u32) -> u32 {
    catch_ffi_panic("dm_skeleton_get_rolls", FfiFallback::ffi_fallback(), || {
    if skel.is_null() || out_rolls.is_null() { return 0; }
    let bones = &unsafe { &*skel }.inner.bones;
    let count = bones.len().min(max_bones as usize);
    for (i, bone) in bones[..count].iter().enumerate() {
        unsafe { out_rolls.add(i).write(bone.roll); }
    }
    count as u32
})
}

/// Position of the skeleton as it is now in its history: a new one if it changed since the last call. It starts at 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_history_position(skel: *mut DmSkeleton) -> u64 {
    catch_ffi_panic("dm_skeleton_history_position", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let DmSkeleton { inner, history } = unsafe { &mut *skel };
    history.position(inner)
})
}

/// Puts the skeleton back as it was at a position. 0, with nothing changed, if there is no such position.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_seek_history(skel: *mut DmSkeleton, position: u64) -> i32 {
    catch_ffi_panic("dm_skeleton_seek_history", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let DmSkeleton { inner, history } = unsafe { &mut *skel };
    i32::from(history.seek(inner, position))
})
}

/// Evaluates the skeleton's current pose + constraints/IK and writes posed world-space bone heads and tails
/// (`max_bones * 3` floats each) for viewport bone overlay & pose gizmo rendering.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_skeleton_eval_world_bones(
    skel: *const DmSkeleton,
    out_heads_xyz: *mut f32,
    out_tails_xyz: *mut f32,
    max_bones: u32,
) -> u32 {
    catch_ffi_panic("dm_skeleton_eval_world_bones", FfiFallback::ffi_fallback(), || {
    if skel.is_null() { return 0; }
    let sk = unsafe { &(*skel).inner };
    let pose = sk.evaluate();
    let n = pose.world_transforms.len().min(max_bones as usize);
    for i in 0..n {
        let h = pose.world_transforms[i].translation;
        let t = pose.world_tails[i];
        if !out_heads_xyz.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), out_heads_xyz.add(i * 3), 3); }
        }
        if !out_tails_xyz.is_null() {
            unsafe { std::ptr::copy_nonoverlapping(t.as_ptr(), out_tails_xyz.add(i * 3), 3); }
        }
    }
    n as u32
})
}

/// Adds a bone TRS keyframe animation clip (`RigAction`) strip onto an NLA track.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_nla_add_bone_strip(
    stack: *mut DmNlaStack,
    track_idx: u32,
    start_frame: f32,
    end_frame: f32,
    blend_mode: u32,
    influence: f32,
    bone_id: u16,
    times: *const f32,
    locs_xyz: *const f32,
    rots_xyzw: *const f32,
    scales_xyz: *const f32,
    key_count: u32,
) -> i32 {
    catch_ffi_panic("dm_nla_add_bone_strip", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || times.is_null() || key_count == 0 { return 0; }
    let st = unsafe { &mut (*stack).inner };
    if (track_idx as usize) >= st.tracks.len() { return 0; }
    let k = key_count as usize;
    let ts = unsafe { slice::from_raw_parts(times, k) };
    let ls = if locs_xyz.is_null() { None } else { Some(unsafe { slice::from_raw_parts(locs_xyz, k * 3) }) };
    let rs = if rots_xyzw.is_null() { None } else { Some(unsafe { slice::from_raw_parts(rots_xyzw, k * 4) }) };
    let ss = if scales_xyz.is_null() { None } else { Some(unsafe { slice::from_raw_parts(scales_xyz, k * 3) }) };
    let mut act = dittomesh_core::RigAction::new("BoneStrip");
    for i in 0..k {
        let loc = ls.map_or([0.0; 3], |a| [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]]);
        let rot = rs.map_or([0.0, 0.0, 0.0, 1.0], |a| [a[i * 4], a[i * 4 + 1], a[i * 4 + 2], a[i * 4 + 3]]);
        let scl = ss.map_or([1.0; 3], |a| [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]]);
        act.add_keyframe(ts[i], bone_id, loc, rot, scl, dittomesh_core::KeyframeInterp::Linear);
    }
    let bm = match blend_mode {
        1 => dittomesh_core::NlaBlendMode::Add,
        2 => dittomesh_core::NlaBlendMode::Subtract,
        3 => dittomesh_core::NlaBlendMode::Combine,
        _ => dittomesh_core::NlaBlendMode::Replace,
    };
    let mut strip = dittomesh_core::NlaStrip::new("BoneStrip", start_frame, end_frame);
    strip.blend_mode = bm;
    strip.influence = influence;
    strip.rig_action = Some(act);
    st.tracks[track_idx as usize].strips.push(strip);
    1
})
}

/// Applies all active NLA tracks at `frame` directly onto `skel`'s pose TRS!
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_nla_apply_to_skeleton(
    stack: *const DmNlaStack,
    skel: *mut DmSkeleton,
    frame: f32,
) -> u32 {
    catch_ffi_panic("dm_nla_apply_to_skeleton", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || skel.is_null() { return 0; }
    unsafe { (*stack).inner.apply_to_skeleton(frame, &mut (*skel).inner) }
})
}

// --- Modifier Stack FFI ---

fn modifier_kind_code(m: &dittomesh_core::Modifier) -> u32 {
    use dittomesh_core::Modifier;
    match m {
        Modifier::Subsurf { .. } => 0,
        Modifier::Mirror { .. } => 1,
        Modifier::Solidify { .. } => 2,
        Modifier::Bevel { .. } => 3,
        Modifier::Array { .. } => 4,
        Modifier::Displace { .. } => 5,
        Modifier::Smooth { .. } => 6,
        Modifier::Decimate { .. } => 7,
        Modifier::VoxelRemesh { .. } => 8,
        Modifier::Boolean { .. } => 9,
        Modifier::SmoothByAngle { .. } => 10,
        Modifier::WeightedNormal { .. } => 11,
        Modifier::Shrinkwrap { .. } => 12,
        Modifier::SimpleDeform { .. } => 13,
        Modifier::Lattice { .. } => 14,
        Modifier::SkeletonLbs { .. } => 15,
        Modifier::SkeletonDqs { .. } => 16,
        Modifier::Weld { .. } => 17,
        Modifier::Triangulate { .. } => 18,
        Modifier::EdgeSplit { .. } => 19,
        Modifier::Screw { .. } => 20,
        Modifier::CurveToTube { .. } => 21,
        Modifier::ScatterOnSurface { .. } => 22,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_count(scene: *const DmScene, mesh_id: u64) -> u32 {
    catch_ffi_panic("dm_modifier_count", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    unsafe { (*scene).inner.get(mesh_id).map_or(0, |m| m.modifiers.entries.len() as u32) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_get_info(
    scene: *const DmScene,
    mesh_id: u64,
    idx: u32,
    out_kind: *mut u32,
    out_enabled: *mut u32,
    out_name_utf8: *mut u8,
    name_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_modifier_get_info", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let Some(entry) = mesh.modifiers.entries.get(idx as usize) else { return 0; };
    if !out_kind.is_null() { unsafe { *out_kind = modifier_kind_code(&entry.modifier); } }
    if !out_enabled.is_null() { unsafe { *out_enabled = u32::from(entry.enabled); } }
    unsafe { copy_utf8_to_c(&entry.name, out_name_utf8, name_cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_set_enabled(scene: *mut DmScene, mesh_id: u64, idx: u32, enabled: u32) -> i32 {
    catch_ffi_panic("dm_modifier_set_enabled", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    if (idx as usize) >= mesh.modifiers.entries.len() { return 0; }
    mesh.modifiers.set_enabled(idx as usize, enabled != 0);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_remove(scene: *mut DmScene, mesh_id: u64, idx: u32) -> i32 {
    catch_ffi_panic("dm_modifier_remove", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.modifiers.remove(idx as usize).is_some())
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_move(scene: *mut DmScene, mesh_id: u64, from_idx: u32, to_idx: u32) -> i32 {
    catch_ffi_panic("dm_modifier_move", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    i32::from(mesh.modifiers.move_entry(from_idx as usize, to_idx as usize))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_clear(scene: *mut DmScene, mesh_id: u64) -> i32 {
    catch_ffi_panic("dm_modifier_clear", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.modifiers.clear();
    1
})
}

fn build_modifier_from_params(
    kind: u32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
    p5: f32,
    p6: f32,
    p7: f32,
) -> Option<(&'static str, dittomesh_core::Modifier)> {
    use dittomesh_core::{MiterMode, Modifier, SimpleDeformMode, TriangulateMethod};
    let finite = |v: f32, def: f32| if v.is_finite() { v } else { def };
    match kind {
        0 => Some(("Subdivision", Modifier::Subsurf {
            levels: (finite(p0, 1.0).round() as i32).clamp(1, 5) as u32,
        })),
        1 => Some(("Mirror", Modifier::Mirror {
            axis: (finite(p0, 0.0).round() as i32).clamp(0, 2) as u32,
            bisect: finite(p1, 1.0) >= 0.5,
            weld_threshold: finite(p2, 0.001).max(0.0),
        })),
        2 => Some(("Solidify", Modifier::Solidify {
            thickness: finite(p0, 0.04).clamp(0.0005, 10.0),
            offset: finite(p1, 0.0).clamp(-1.0, 1.0),
        })),
        3 => Some(("Bevel", Modifier::Bevel {
            width: finite(p0, 0.04).clamp(0.0005, 5.0),
            segments: (finite(p1, 2.0).round() as i32).clamp(1, 16) as u32,
            profile: finite(p2, 0.5).clamp(0.0, 1.0),
            clamp_overlap: finite(p3, 1.0) >= 0.5,
            angle_limit_rad: finite(p4, 30.0).clamp(0.0, 180.0).to_radians(),
            use_weights: false,
            miter: MiterMode::Sharp,
        })),
        4 => Some(("Array", Modifier::Array {
            count: (finite(p0, 3.0).round() as i32).clamp(1, 64) as u32,
            offset: [finite(p1, 2.2), finite(p2, 0.0), finite(p3, 0.0)],
            circular: finite(p4, 0.0) >= 0.5,
            circular_axis: (finite(p5, 1.0).round() as i32).clamp(0, 2) as u32,
            circular_angle_rad: finite(p6, 360.0).clamp(1.0, 360.0).to_radians(),
            randomize_pos: finite(p7, 0.0).clamp(0.0, 10.0),
            seed: 1,
        })),
        5 => Some(("Displace", Modifier::Displace {
            strength: finite(p0, 0.1).clamp(-5.0, 5.0),
        })),
        6 => Some(("Smooth", Modifier::Smooth {
            strength: finite(p0, 0.5).clamp(0.01, 1.0),
            iterations: (finite(p1, 3.0).round() as i32).clamp(1, 50) as u32,
        })),
        7 => Some(("Decimate", Modifier::Decimate {
            ratio: finite(p0, 0.5).clamp(0.05, 0.99),
            preserve_boundaries: finite(p1, 1.0) >= 0.5,
        })),
        8 => Some(("Voxel Remesh", Modifier::VoxelRemesh {
            voxel_size: finite(p0, 0.08).clamp(0.005, 2.0),
            smooth_iterations: (finite(p1, 2.0).round() as i32).clamp(0, 16) as u32,
        })),
        10 => Some(("Smooth by Angle", Modifier::SmoothByAngle {
            angle_degrees: finite(p0, 30.0).clamp(0.0, 180.0),
        })),
        11 => Some(("Weighted Normal", Modifier::WeightedNormal {
            keep_sharp: finite(p0, 1.0) >= 0.5,
        })),
        13 => {
            let mode = match (finite(p0, 0.0).round() as i32).clamp(0, 3) {
                1 => SimpleDeformMode::Bend,
                2 => SimpleDeformMode::Taper,
                3 => SimpleDeformMode::Stretch,
                _ => SimpleDeformMode::Twist,
            };
            Some(("Simple Deform", Modifier::SimpleDeform {
                mode,
                factor: finite(p1, 0.75).clamp(-6.283_185, 6.283_185),
                axis: (finite(p2, 1.0).round() as i32).clamp(0, 2) as u32,
            }))
        }
        17 => Some(("Weld", Modifier::Weld {
            threshold: finite(p0, 0.01).clamp(0.0, 2.0),
        })),
        18 => {
            let method = match (finite(p0, 2.0).round() as i32).clamp(0, 2) {
                0 => TriangulateMethod::Fixed,
                1 => TriangulateMethod::Clip,
                _ => TriangulateMethod::Beauty,
            };
            Some(("Triangulate", Modifier::Triangulate { method }))
        }
        19 => Some(("Edge Split", Modifier::EdgeSplit {
            angle_degrees: finite(p0, 30.0).clamp(0.0, 180.0),
        })),
        20 => Some(("Screw", Modifier::Screw {
            angle_rad: finite(p0, 360.0).clamp(1.0, 1440.0).to_radians(),
            screw_offset: finite(p1, 0.0).clamp(-20.0, 20.0),
            steps: (finite(p2, 16.0).round() as i32).clamp(3, 128) as u32,
            axis: (finite(p3, 1.0).round() as i32).clamp(0, 2) as u32,
        })),
        _ => None,
    }
}

/// Adds (`idx == u32::MAX`) or updates-in-place (`idx < count`) a modifier slot with per-slot cache preservation.
/// Returns the slot index on success, or `-1` on invalid arguments.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_modifier_set_slot(
    scene: *mut DmScene,
    mesh_id: u64,
    idx: u32,
    kind: u32,
    enabled: u32,
    p0: f32,
    p1: f32,
    p2: f32,
    p3: f32,
    p4: f32,
    p5: f32,
    p6: f32,
    p7: f32,
) -> i32 {
    catch_ffi_panic("dm_modifier_set_slot", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return -1; }
    let (name, modifier) = if kind == 21 {
        let target_id = if p0.is_finite() && p0 > 0.0 { p0.round() as u64 } else { 0 };
        let offset = if p1.is_finite() { p1.clamp(-5.0, 5.0) } else { 0.0 };
        let mode = if p2.is_finite() { (p2.round() as i32).clamp(0, 1) as u32 } else { 0 };
        let found = if target_id != mesh_id { unsafe { (*scene).inner.get(target_id) } } else { None };
        let target = found.map(|mesh| mesh.geom.clone_for_undo()).unwrap_or_default();
        let source = found.map(|mesh| dittomesh_core::modifiers::TargetSource::of(target_id, mesh));
        ("Shrinkwrap", dittomesh_core::Modifier::Shrinkwrap { target, source, offset, mode })
    } else {
        let Some(built) = build_modifier_from_params(kind, p0, p1, p2, p3, p4, p5, p6, p7) else {
            return -1;
        };
        built
    };
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return -1; };
    if idx == u32::MAX {
        let new_idx = mesh.modifiers.push(name, modifier);
        if enabled == 0 {
            mesh.modifiers.set_enabled(new_idx, false);
        }
        new_idx as i32
    } else if mesh.modifiers.replace_slot(idx as usize, name, enabled != 0, modifier) {
        idx as i32
    } else {
        -1
    }
})
}

/// Applies the single modifier at `idx` onto `mesh_id`'s base geometry as 1 undo step and removes that slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_apply_at(scene: *mut DmScene, mesh_id: u64, idx: u32) -> EditResult {
    catch_ffi_panic("dm_modifier_apply_at", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    unsafe { (*scene).inner.refresh_modifier_targets(mesh_id, true) };
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    if (idx as usize) >= mesh.modifiers.entries.len() {
        return EditResult::default();
    }
    // Without paint to move there is nothing that can fail.
    let _ = mesh.apply_modifiers(Some(idx as usize), &mut []);
    EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: mesh.topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
        face_count: mesh.topo.as_ref().map_or(mesh.geom.tri_count() as u32, |t| t.live_face_count() as u32),
        tri_count: mesh.geom.tri_count() as u32,
    }
})
}

/// Applies the modifier at `idx`, or with `u32::MAX` every enabled one, to a mesh with painted textures: a Voxel Remesh
/// among them moves the layers of `stack` to a new UV layout, as steps of the stack's own history. `out_report` tells how
/// the last such remesh went, with the status codes of [`dm_mesh_dynamesh`]. On an error, `0` is returned and the mesh,
/// its modifiers and its layers are as before. `stack` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_apply_painted(
    scene: *mut DmScene,
    mesh_id: u64,
    idx: u32,
    stack: *mut DmMaterialStack,
    out_report: *mut DmDynaMeshReport,
) -> i32 {
    unsafe { dm_modifier_apply_with_stacks(scene, mesh_id, idx, &raw const stack, 1, out_report) }
}

/// `dm_modifier_apply_painted` for a mesh with several stacks, each with the material that it belongs to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_apply_with_stacks(
    scene: *mut DmScene,
    mesh_id: u64,
    idx: u32,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    out_report: *mut DmDynaMeshReport,
) -> i32 {
    let mut report = DmDynaMeshReport { status: 4, ..Default::default() };
    if !scene.is_null() {
        report = catch_ffi_panic("dm_modifier_apply_painted", report, || {
            unsafe { (*scene).inner.refresh_modifier_targets(mesh_id, true) };
            let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return report };
            let only = (idx != u32::MAX).then_some(idx as usize);
            if only.is_some_and(|i| i >= mesh.modifiers.entries.len()) {
                return report;
            }
            let mut stacks = unsafe { stacks_in(stacks, stack_count) };
            let done = mesh.apply_modifiers(only, &mut layers_of(&mut stacks));
            if let Ok(Some(r)) = &done
                && r.paint.transferred
            {
                stacks.iter_mut().for_each(|stack| stack.forget_views());
            }
            dynamesh_report(done.map(Option::unwrap_or_default))
        });
    }
    if !out_report.is_null() {
        unsafe { *out_report = report };
    }
    i32::from(report.status == 0)
}

/// Creates a clean empty mesh object in the scene (e.g. for starting a fresh retopology cage).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_create_empty_mesh(scene: *mut DmScene) -> u64 {
    catch_ffi_panic("dm_scene_create_empty_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let mesh = dittomesh_core::Mesh::from_parts("Retopo", dittomesh_core::GeometryStore::default(), None);
    unsafe { (*scene).inner.add_mesh(mesh) }
})
}

/// Snaps a 3D point onto the nearest point on `target_id` offset by `offset`, writing `[px, py, pz, nx, ny, nz]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_retopo_snap_point(
    scene: *const DmScene,
    target_id: u64,
    x: f32,
    y: f32,
    z: f32,
    offset: f32,
    out_pos_nrm6: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_retopo_snap_point", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_pos_nrm6.is_null() {
        return 0;
    }
    let Some(target) = (unsafe { (*scene).inner.get(target_id) }) else {
        return 0;
    };
    let Some((pos, nrm)) = dittomesh_core::snap_point_on_mesh(target, [x, y, z], offset) else {
        return 0;
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_pos_nrm6, 6) };
    out[0] = pos[0];
    out[1] = pos[1];
    out[2] = pos[2];
    out[3] = nrm[0];
    out[4] = nrm[1];
    out[5] = nrm[2];
    1
})
}

/// Adds a surface-snapped, auto-welded quad to `mesh_id` from 4 corners (`corners12`), snapping to `target_id` if nonzero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_retopo_add_quad(
    scene: *mut DmScene,
    mesh_id: u64,
    target_id: u64,
    corners12: *const f32,
    weld_radius: f32,
    offset: f32,
) -> EditResult {
    catch_ffi_panic("dm_retopo_add_quad", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || corners12.is_null() {
        return EditResult::default();
    }
    let sc = unsafe { &mut (*scene).inner };
    let c = unsafe { std::slice::from_raw_parts(corners12, 12) };
    let corners = [
        [c[0], c[1], c[2]],
        [c[3], c[4], c[5]],
        [c[6], c[7], c[8]],
        [c[9], c[10], c[11]],
    ];
    with_mesh_pair_mut(sc, mesh_id, target_id, |mesh, target| {
        mesh.push_undo_snapshot("Retopo Add Quad");
        dittomesh_core::retopo_add_quad(mesh, target.map(|m| &m.geom), corners, weld_radius, offset)
    })
    .unwrap_or_default()
})
}

/// Extrudes a surface-snapped quad from the nearest open boundary edge of `mesh_id` toward `(x, y, z)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_retopo_extrude_edge(
    scene: *mut DmScene,
    mesh_id: u64,
    target_id: u64,
    x: f32,
    y: f32,
    z: f32,
    weld_radius: f32,
    offset: f32,
) -> EditResult {
    catch_ffi_panic("dm_retopo_extrude_edge", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let sc = unsafe { &mut (*scene).inner };
    with_mesh_pair_mut(sc, mesh_id, target_id, |mesh, target| {
        mesh.push_undo_snapshot("Retopo Extrude Edge");
        dittomesh_core::retopo_extrude_boundary_edge(mesh, target.map(|m| &m.geom), [x, y, z], weld_radius, offset)
    })
    .unwrap_or_default()
})
}

/// Snaps vertices of `mesh_id` onto `target_id` with optional tangential Laplacian relaxation (`relax_strength > 0`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_retopo_snap_relax(
    scene: *mut DmScene,
    mesh_id: u64,
    target_id: u64,
    offset: f32,
    relax_strength: f32,
    iterations: u32,
    selected_only: u32,
) -> u32 {
    catch_ffi_panic("dm_retopo_snap_relax", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || target_id == 0 || target_id == mesh_id {
        return 0;
    }
    let sc = unsafe { &mut (*scene).inner };
    with_mesh_pair_mut(sc, mesh_id, target_id, |mesh, target| {
        let Some(target) = target else { return 0; };
        mesh.push_undo_snapshot(if relax_strength > 1e-4 { "Retopo Relax" } else { "Retopo Snap" });
        dittomesh_core::retopo_snap_and_relax(mesh, &target.geom, offset, relax_strength, iterations, selected_only != 0)
    })
    .unwrap_or(0)
})
}

/// Interactive Knife Polyline Cut (`D3D-35`): cuts active mesh along `point_count` 3D points with view direction `(vx, vy, vz)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_edit_knife_cut_polyline(
    scene: *mut DmScene,
    mesh_id: u64,
    points_xyz: *const f32,
    point_count: u32,
    vx: f32,
    vy: f32,
    vz: f32,
) -> EditResult {
    catch_ffi_panic("dm_edit_knife_cut_polyline", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || points_xyz.is_null() || point_count < 2 {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    let slice = unsafe { std::slice::from_raw_parts(points_xyz, (point_count as usize) * 3) };
    let pts: Vec<[f32; 3]> = slice.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
    mesh.knife_cut_polyline(&pts, [vx, vy, vz])
})
}

/// Interactive Vertex Slide (`D3D-35`, `GG` in Vertex mode): slides selected vertices along connected edges.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_edit_vertex_slide(
    scene: *mut DmScene,
    mesh_id: u64,
    factor: f32,
    gx: f32,
    gy: f32,
    gz: f32,
    clamp: u32,
) -> u32 {
    catch_ffi_panic("dm_edit_vertex_slide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    mesh.vertex_slide_ex(factor, [gx, gy, gz], clamp != 0)
})
}

/// Copies up to `max_lines` lines, and returns how many there are.
unsafe fn copy_lines<T: Copy>(lines: &[T], out: *mut f32, max_lines: u32) -> u32 {
    let n = lines.len().min(max_lines as usize);
    if !out.is_null() && n > 0 {
        unsafe { std::ptr::copy_nonoverlapping(lines.as_ptr().cast::<u8>(), out.cast::<u8>(), n * size_of::<T>()); }
    }
    lines.len() as u32
}

/// The edges that `dm_edit_loop_cut_multi` would add across faces, without changing the mesh: six floats for the two ends of each.
/// Without `start_edge` or a selected edge there are none.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_preview_loop_cut(
    scene: *mut DmScene, mesh_id: u64, start_edge: u32, cuts: u32, offset: f32, out_lines: *mut f32, max_lines: u32,
) -> u32 {
    catch_ffi_panic("dm_preview_loop_cut", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    unsafe { copy_lines(&mesh.loop_cut_lines(start_edge, cuts, offset), out_lines, max_lines) }
})
}

/// The selected edges, and where `dm_edit_edge_slide` would put them: twelve floats for the old and then the new ends of each.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_preview_edge_slide(
    scene: *mut DmScene, mesh_id: u64, factor: f32, clamp: u32, even: u32, out_lines: *mut f32, max_lines: u32,
) -> u32 {
    catch_ffi_panic("dm_preview_edge_slide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    unsafe { copy_lines(&mesh.edge_slide_lines(factor, clamp != 0, even != 0), out_lines, max_lines) }
})
}

/// The edges at the vertices that `dm_edit_vertex_slide` would move, laid out as by `dm_preview_edge_slide`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_preview_vertex_slide(
    scene: *mut DmScene, mesh_id: u64, factor: f32, gx: f32, gy: f32, gz: f32, clamp: u32, out_lines: *mut f32, max_lines: u32,
) -> u32 {
    catch_ffi_panic("dm_preview_vertex_slide", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    unsafe { copy_lines(&mesh.vertex_slide_lines(factor, [gx, gy, gz], clamp != 0), out_lines, max_lines) }
})
}

/// Interactive Bridge Edge Loops (`D3D-35`): automatically detects and bridges two selected or open boundary loops.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_edit_bridge_selected_loops(
    scene: *mut DmScene,
    mesh_id: u64,
    segments: u32,
) -> EditResult {
    catch_ffi_panic("dm_edit_bridge_selected_loops", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    mesh.bridge_selected_edge_loops(segments.clamp(1, 32))
})
}

/// Exact Scene Snap Query (`D3D-35`): snaps `(px, py, pz)` to nearest Vertex (`1`), Edge (`2`), or Face (`4`)
/// across visible scene meshes (excluding `ignore_mesh_id`). Writes `[x, y, z, nx, ny, nz]` into `out_pos_nrm6`.
/// Returns hit kind (`1`, `2`, `4`) or `0` if no hit within `max_dist`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_snap_query(
    scene: *const DmScene,
    ignore_mesh_id: u64,
    px: f32,
    py: f32,
    pz: f32,
    snap_mask: u32,
    max_dist: f32,
    out_pos_nrm6: *mut f32,
) -> u32 {
    catch_ffi_panic("dm_snap_query", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_pos_nrm6.is_null() {
        return 0;
    }
    let sc = unsafe { &(*scene).inner };
    let Some(hit) = dittomesh_core::snap_query_scene(sc, ignore_mesh_id, [px, py, pz], snap_mask, max_dist) else {
        return 0;
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_pos_nrm6, 6) };
    out[0] = hit.position[0];
    out[1] = hit.position[1];
    out[2] = hit.position[2];
    out[3] = hit.normal[0];
    out[4] = hit.normal[1];
    out[5] = hit.normal[2];
    hit.kind
})
}

/// Lasso Trim (`D3D-37`): removes geometry projecting inside `poly_uv` (2 floats per point) onto `(axis_u, axis_v)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_lasso_trim(
    scene: *mut DmScene,
    mesh_id: u64,
    poly_uv: *const f32,
    point_count: u32,
    ux: f32, uy: f32, uz: f32,
    vx: f32, vy: f32, vz: f32,
    invert: u32,
) -> EditResult {
    catch_ffi_panic("dm_sculpt_lasso_trim", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || poly_uv.is_null() || point_count < 3 {
        return EditResult::default();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return EditResult::default();
    };
    let slice = unsafe { std::slice::from_raw_parts(poly_uv, (point_count as usize) * 2) };
    let pts: Vec<[f32; 2]> = slice.chunks_exact(2).map(|c| [c[0], c[1]]).collect();
    mesh.lasso_trim(&pts, [ux, uy, uz], [vx, vy, vz], invert != 0)
})
}

/// Computes Sculpt Mode pivot (`0=Origin, 1=UnmaskedCenter, 2=MaskBorder, 3=ActiveVertex, 4=SurfacePoint`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_compute_pivot(
    scene: *const DmScene,
    mesh_id: u64,
    mode: u32,
    active_vert: u32,
    sx: f32, sy: f32, sz: f32,
    out_xyz3: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_sculpt_compute_pivot", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_xyz3.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return 0;
    };
    let pm = match mode {
        1 => dittomesh_core::SculptPivotMode::UnmaskedCenter,
        2 => dittomesh_core::SculptPivotMode::MaskBorder,
        3 => dittomesh_core::SculptPivotMode::ActiveVertex,
        4 => dittomesh_core::SculptPivotMode::SurfacePoint,
        _ => dittomesh_core::SculptPivotMode::Origin,
    };
    let active = if active_vert == u32::MAX { None } else { Some(active_vert) };
    let p = mesh.compute_sculpt_pivot(pm, active, [sx, sy, sz]);
    let out = unsafe { std::slice::from_raw_parts_mut(out_xyz3, 3) };
    out.copy_from_slice(&p);
    1
})
}

/// Applies a procedural 3D tangent-space VDM stamp preset (`0=Horn, 1=Ear, 2=Scale, 3=Rivet`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_dab_vdm_preset(
    scene: *mut DmScene,
    mesh_id: u64,
    preset_id: u32,
    cx: f32, cy: f32, cz: f32,
    nx: f32, ny: f32, nz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    angle: f32,
    invert: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_dab_vdm_preset", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let mut stamp = dittomesh_core::vdm_preset(preset_id, 48);
    stamp.angle = angle;
    let params = dittomesh_core::BrushParams {
        radius: radius.max(1e-4),
        strength: strength.clamp(0.0, 2.0),
        invert: if invert != 0 { 1 } else { 0 },
        ..dittomesh_core::BrushParams::default()
    };
    mesh.sculpt_dab_vdm([cx, cy, cz], [nx, ny, nz], [dx, dy, dz], params, &stamp).modified_vertices
})
}

/// Applies a 2D Stencil / Rake / Tiled textured sculpt dab (`preset_id: 0..3`, `mapping: 0..4`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_dab_textured_preset(
    scene: *mut DmScene,
    mesh_id: u64,
    preset_id: u32,
    mapping_mode: u32,
    cx: f32, cy: f32, cz: f32,
    nx: f32, ny: f32, nz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    angle: f32,
    scale: f32,
    invert: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_dab_textured_preset", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let mapping = match mapping_mode {
        1 => dittomesh_core::TextureMappingMode::ViewPlane,
        2 => dittomesh_core::TextureMappingMode::Tiled,
        3 => dittomesh_core::TextureMappingMode::Stencil,
        4 => dittomesh_core::TextureMappingMode::Rake,
        _ => dittomesh_core::TextureMappingMode::AreaPlane,
    };
    let stamp = dittomesh_core::alpha_stamp_preset(preset_id, 48, mapping, angle, scale);
    let params = dittomesh_core::BrushParams {
        radius: radius.max(1e-4),
        strength: strength.clamp(0.0, 2.0),
        invert: if invert != 0 { 1 } else { 0 },
        ..dittomesh_core::BrushParams::default()
    };
    mesh.sculpt_dab_textured([cx, cy, cz], [nx, ny, nz], [dx, dy, dz], params, &stamp).modified_vertices
})
}

/// Multi-Plane Scrape hard-surface bevel ridge dab (`plane_angle_rad` in `(0.1..2.9)`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_multi_plane_scrape(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32, cy: f32, cz: f32,
    nx: f32, ny: f32, nz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    plane_angle_rad: f32,
    invert: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_multi_plane_scrape", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let params = dittomesh_core::BrushParams {
        radius: radius.max(1e-4),
        strength: strength.clamp(0.0, 2.0),
        invert: if invert != 0 { 1 } else { 0 },
        ..dittomesh_core::BrushParams::default()
    };
    mesh.sculpt_multi_plane_scrape_dab([cx, cy, cz], [nx, ny, nz], [dx, dy, dz], plane_angle_rad, params).modified_vertices
})
}

/// Boundary Deform brush (`0=Bend, 1=Twist, 2=Expand, 3=Inflate, 4=Smooth`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_boundary_deform(
    scene: *mut DmScene,
    mesh_id: u64,
    cx: f32, cy: f32, cz: f32,
    nx: f32, ny: f32, nz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    mode: u32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_boundary_deform", FfiFallback::ffi_fallback(), || {
    if scene.is_null() {
        return 0;
    }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else {
        return 0;
    };
    let bmode = match mode {
        1 => dittomesh_core::BoundaryDeformMode::Twist,
        2 => dittomesh_core::BoundaryDeformMode::Expand,
        3 => dittomesh_core::BoundaryDeformMode::Inflate,
        4 => dittomesh_core::BoundaryDeformMode::Smooth,
        _ => dittomesh_core::BoundaryDeformMode::Bend,
    };
    mesh.sculpt_boundary_deform([cx, cy, cz], [nx, ny, nz], [dx, dy, dz], radius.max(1e-4), strength.clamp(0.0, 2.0), bmode)
})
}

/// Scene Project brush: projects sculpted vertices onto `target_id` along `(dx, dy, dz)` (or vertex normals if zero).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_sculpt_scene_project(
    scene: *mut DmScene,
    mesh_id: u64,
    target_id: u64,
    cx: f32, cy: f32, cz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    max_dist: f32,
) -> u32 {
    catch_ffi_panic("dm_sculpt_scene_project", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || target_id == 0 || target_id == mesh_id {
        return 0;
    }
    let sc = unsafe { &mut (*scene).inner };
    let params = dittomesh_core::BrushParams {
        radius: radius.max(1e-4),
        strength: strength.clamp(0.0, 1.0),
        ..dittomesh_core::BrushParams::default()
    };
    with_mesh_pair_mut(sc, mesh_id, target_id, |mesh, target| {
        let Some(target) = target else { return 0; };
        mesh.sculpt_scene_project_dab(target, [cx, cy, cz], [dx, dy, dz], params, max_dist.max(0.05)).modified_vertices
    })
    .unwrap_or(0)
})
}

/// Evaluates a 3D Cubic Bézier Spline with per-point `[x, y, z, radius, tilt]` and bevel profile
/// (`0=Circle, 1=Square, 2=Ribbon, 3=Star`) into a quad mesh with UV0. Updates `target_mesh_id` if non-zero.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_curve_bezier_mesh(
    scene: *mut DmScene,
    target_mesh_id: u64,
    points_xyzrt: *const f32,
    point_count: u32,
    cyclic: u32,
    samples_per_seg: u32,
    base_radius: f32,
    sides: u32,
    profile_kind: u32,
    fill_caps: u32,
) -> u64 {
    catch_ffi_panic("dm_curve_bezier_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || points_xyzrt.is_null() || point_count < 2 {
        return DM_INVALID_MESH_ID;
    }
    let slice = unsafe { std::slice::from_raw_parts(points_xyzrt, (point_count as usize) * 5) };
    let mut spline = dittomesh_core::BezierSpline3D::new(cyclic != 0);
    for c in slice.chunks_exact(5) {
        let mut pt = dittomesh_core::BezierPoint3D::new([c[0], c[1], c[2]], [c[0], c[1], c[2]], [c[0], c[1], c[2]]);
        pt.radius = c[3].max(0.02);
        pt.tilt = c[4];
        spline.points.push(pt);
    }
    spline.recompute_auto_handles();
    let r = base_radius.max(0.005);
    let sps = samples_per_seg.clamp(2, 64);
    let mesh = match profile_kind {
        1 => spline.sweep_profile(sps, &[[-r, -r], [r, -r], [r, r], [-r, r]], fill_caps != 0),
        2 => spline.sweep_profile(sps, &[[-r, -r * 0.18], [r, -r * 0.18], [r, r * 0.18], [-r, r * 0.18]], fill_caps != 0),
        3 => {
            let mut star = Vec::with_capacity(10);
            for i in 0..10 {
                let a = (i as f32 / 10.0) * std::f32::consts::TAU;
                let rad = if i % 2 == 0 { r } else { r * 0.45 };
                star.push([a.cos() * rad, a.sin() * rad]);
            }
            spline.sweep_profile(sps, &star, fill_caps != 0)
        }
        _ => spline.to_tube_mesh(sps, r, sides.clamp(3, 64), fill_caps != 0),
    };
    unsafe { &mut (*scene).inner }.put_generated(target_mesh_id, mesh)
})
}

/// Evaluates a rational tensor-product NURBS surface (`nu * nv` control points `[x, y, z, w]`)
/// into a smooth quad mesh with continuous UV0. Updates `target_mesh_id` if non-zero.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_nurbs_surface_mesh(
    scene: *mut DmScene,
    target_mesh_id: u64,
    nu: u32,
    nv: u32,
    degree_u: u32,
    degree_v: u32,
    grid_xyzw: *const f32,
    res_u: u32,
    res_v: u32,
) -> u64 {
    catch_ffi_panic("dm_nurbs_surface_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || grid_xyzw.is_null() || nu < 2 || nv < 2 {
        return DM_INVALID_MESH_ID;
    }
    let total = (nu as usize) * (nv as usize);
    let slice = unsafe { std::slice::from_raw_parts(grid_xyzw, total * 4) };
    let grid: Vec<[f32; 4]> = slice.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3].max(0.05)]).collect();
    let du = (degree_u as usize).clamp(1, (nu as usize) - 1);
    let dv = (degree_v as usize).clamp(1, (nv as usize) - 1);
    let surf = dittomesh_core::NurbsSurface3D::clamped_uniform(nu as usize, nv as usize, du, dv, grid);
    let mesh = surf.to_mesh(res_u.clamp(2, 64), res_v.clamp(2, 64));
    unsafe { &mut (*scene).inner }.put_generated(target_mesh_id, mesh)
})
}

/// Evaluates an additive/subtractive Metaball implicit field (`prims_f32_10`: 10 floats per primitive:
/// `[kind(0=Ball,1=Capsule,2=Ellipsoid), ax, ay, az, bx, by, bz, radius, _, negative_flag]`) via Dual Surface Nets.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_metaball_field_mesh(
    scene: *mut DmScene,
    target_mesh_id: u64,
    prims_f32_10: *const f32,
    prim_count: u32,
    threshold: f32,
    voxel_size: f32,
) -> u64 {
    catch_ffi_panic("dm_metaball_field_mesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || prims_f32_10.is_null() || prim_count == 0 {
        return DM_INVALID_MESH_ID;
    }
    let slice = unsafe { std::slice::from_raw_parts(prims_f32_10, (prim_count as usize) * 10) };
    let mut field = dittomesh_core::MetaballField::new(threshold);
    for c in slice.chunks_exact(10) {
        let kind = c[0].round() as u32;
        let a = [c[1], c[2], c[3]];
        let b = [c[4], c[5], c[6]];
        let rad = c[7].max(0.05);
        let neg = c[9] > 0.5;
        match kind {
            1 => field.add_capsule(a, b, rad, neg),
            2 => field.add_ellipsoid(a, [b[0].max(0.05), b[1].max(0.05), b[2].max(0.05)], neg),
            _ => field.add_ball(a, rad, neg),
        }
    }
    let mesh = field.to_mesh(voxel_size.clamp(0.02, 1.0));
    unsafe { &mut (*scene).inner }.put_generated(target_mesh_id, mesh)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_subsurf(scene: *mut DmScene, mesh_id: u64, levels: u32) -> u32 {
    catch_ffi_panic("dm_modifier_add_subsurf", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Subdivision", dittomesh_core::Modifier::Subsurf { levels: levels.clamp(1, 5) }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_mirror(scene: *mut DmScene, mesh_id: u64, axis: u32, bisect: u32, weld_threshold: f32) -> u32 {
    catch_ffi_panic("dm_modifier_add_mirror", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Mirror", dittomesh_core::Modifier::Mirror { axis: axis.min(2), bisect: bisect != 0, weld_threshold }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_solidify(scene: *mut DmScene, mesh_id: u64, thickness: f32, offset: f32) -> u32 {
    catch_ffi_panic("dm_modifier_add_solidify", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Solidify", dittomesh_core::Modifier::Solidify { thickness, offset }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_bevel(scene: *mut DmScene, mesh_id: u64, width: f32, segments: u32, profile: f32) -> u32 {
    catch_ffi_panic("dm_modifier_add_bevel", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Bevel", dittomesh_core::Modifier::Bevel {
        width,
        segments: segments.max(1),
        profile,
        clamp_overlap: true,
        angle_limit_rad: 0.523_598_8,
        use_weights: false,
        miter: dittomesh_core::MiterMode::Sharp,
    }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_decimate(scene: *mut DmScene, mesh_id: u64, ratio: f32, preserve_boundaries: u32) -> u32 {
    catch_ffi_panic("dm_modifier_add_decimate", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Decimate", dittomesh_core::Modifier::Decimate { ratio, preserve_boundaries: preserve_boundaries != 0 }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_voxel_remesh(scene: *mut DmScene, mesh_id: u64, voxel_size: f32, smooth_iters: u32) -> u32 {
    catch_ffi_panic("dm_modifier_add_voxel_remesh", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Voxel Remesh", dittomesh_core::Modifier::VoxelRemesh { voxel_size, smooth_iterations: smooth_iters }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_smooth(scene: *mut DmScene, mesh_id: u64, strength: f32, iterations: u32) -> u32 {
    catch_ffi_panic("dm_modifier_add_smooth", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Smooth", dittomesh_core::Modifier::Smooth { strength, iterations }) as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_add_array(scene: *mut DmScene, mesh_id: u64, count: u32, ox: f32, oy: f32, oz: f32) -> u32 {
    catch_ffi_panic("dm_modifier_add_array", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return u32::MAX; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return u32::MAX; };
    mesh.modifiers.push("Array", dittomesh_core::Modifier::Array {
        count: count.max(1),
        offset: [ox, oy, oz],
        circular: false,
        circular_axis: 1,
        circular_angle_rad: std::f32::consts::TAU,
        randomize_pos: 0.0,
        seed: 0,
    }) as u32
})
}

/// Evaluates all enabled modifiers on `mesh_id`, commits the result onto `mesh_id` as 1 undo step,
/// and clears the modifier stack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_modifier_apply_all(scene: *mut DmScene, mesh_id: u64) -> EditResult {
    catch_ffi_panic("dm_modifier_apply_all", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    unsafe { (*scene).inner.refresh_modifier_targets(mesh_id, true) };
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    if mesh.modifiers.entries.is_empty() {
        return EditResult {
            vert_count: mesh.geom.vertex_count() as u32,
            edge_count: mesh.topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
            face_count: mesh.topo.as_ref().map_or(mesh.geom.tri_count() as u32, |t| t.live_face_count() as u32),
            tri_count: mesh.geom.tri_count() as u32,
        };
    }
    // Without paint to move there is nothing that can fail.
    let _ = mesh.apply_modifiers(None, &mut []);
    EditResult {
        vert_count: mesh.geom.vertex_count() as u32,
        edge_count: mesh.topo.as_ref().map_or(0, |t| t.live_edge_count() as u32),
        face_count: mesh.topo.as_ref().map_or(mesh.geom.tri_count() as u32, |t| t.live_face_count() as u32),
        tri_count: mesh.geom.tri_count() as u32,
    }
})
}

// --- MaterialLayerStack Frontend Bridge ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_layer_count(stack: *const DmMaterialStack) -> u32 {
    catch_ffi_panic("dm_mat_stack_layer_count", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    unsafe { (*stack).inner.flat_layer_count() as u32 }
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_layer_info(
    stack: *const DmMaterialStack,
    idx: u32,
    out_id: *mut u32,
    out_kind: *mut u32,
    out_visible: *mut u32,
    out_opacity: *mut f32,
    out_blend: *mut u32,
    out_channels: *mut u32,
    out_name_utf8: *mut u8,
    name_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_layer_info", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let Some((layer, _, _)) = unsafe { &(*stack).inner }.flat_layer_at(idx as usize) else { return 0; };
    let kind_code = match layer.kind {
        dittomesh_core::MaterialLayerKind::Fill { .. } => 0u32,
        dittomesh_core::MaterialLayerKind::Paint { .. } => 1u32,
        dittomesh_core::MaterialLayerKind::ProceduralGraph { .. } => 2u32,
        dittomesh_core::MaterialLayerKind::Adjustment { .. } => 3u32,
        dittomesh_core::MaterialLayerKind::Group { .. } => 4u32,
    };
    if !out_id.is_null() { unsafe { *out_id = layer.id; } }
    if !out_kind.is_null() { unsafe { *out_kind = kind_code; } }
    if !out_visible.is_null() { unsafe { *out_visible = u32::from(layer.visible); } }
    if !out_opacity.is_null() { unsafe { *out_opacity = layer.opacity; } }
    if !out_blend.is_null() { unsafe { *out_blend = layer.blend_mode as u32; } }
    if !out_channels.is_null() { unsafe { *out_channels = layer.channels.0; } }
    unsafe { copy_utf8_to_c(&layer.name, out_name_utf8, name_cap) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_remove_layer(stack: *mut DmMaterialStack, layer_id: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_remove_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    i32::from(unsafe { (*stack).inner.remove_layer(layer_id) })
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_duplicate_layer(stack: *mut DmMaterialStack, layer_id: u32) -> u32 {
    catch_ffi_panic("dm_mat_stack_duplicate_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    unsafe { (*stack).inner.duplicate_layer(layer_id).unwrap_or(0) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_fill(stack: *mut DmMaterialStack, layer_id: u32, white: i32) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_fill", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let (w, h) = (st.width, st.height);
    let mask = if white != 0 { dittomesh_core::MaskStack::white(w, h) } else { dittomesh_core::MaskStack::black(w, h) };
    i32::from(st.edit_layer_mask(layer_id, |old| *old = mask))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_invert_mask(stack: *mut DmMaterialStack, layer_id: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_invert_mask", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let Some(layer) = st.get_layer_mut(layer_id) else { return 0; };
    if !layer.mask.enabled {
        return 0;
    }
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.invert_final = !mask.invert_final))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_clear_mask(stack: *mut DmMaterialStack, layer_id: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_clear_mask", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| *mask = dittomesh_core::MaskStack::default()))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_noise(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    scale: f32,
    balance: f32,
    contrast: f32,
    seed: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_noise", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::TriplanarNoise {
            scale: scale.max(0.1),
            octaves: 4,
            balance: balance.clamp(0.0, 1.0),
            contrast: contrast.clamp(0.01, 0.99),
            seed,
        },
        dittomesh_core::LayerBlendMode::Normal,
        1.0,
    )))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_layer_filter(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    filter_kind: u32,
    p0: f32,
    p1: f32,
    p2: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_layer_filter", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let filter = match filter_kind {
        0 => dittomesh_core::LayerFilter::Levels {
            in_low: p0.clamp(0.0, 0.95),
            in_mid: p1.clamp(0.05, 0.95),
            in_high: p2.clamp(0.05, 1.0),
            out_low: 0.0,
            out_high: 1.0,
        },
        1 => dittomesh_core::LayerFilter::Hsl {
            hue_shift: p0,
            saturation: p1,
            lightness: p2,
        },
        2 => dittomesh_core::LayerFilter::Blur { radius: p0.clamp(0.5, 16.0) },
        3 => dittomesh_core::LayerFilter::Sharpen { intensity: p0.clamp(0.0, 4.0) },
        _ => dittomesh_core::LayerFilter::Invert,
    };
    i32::from(st.edit_layer_filters(layer_id, |filters| filters.push(filter.into())))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_alignment(
    stack: *mut DmMaterialStack,
    alignment_mode: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_alignment", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    unsafe {
        (*stack).inner.brush_alignment = dittomesh_core::material_layers::BrushAlignment::from_u32(alignment_mode);
    }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_clear_layer_filters(
    stack: *mut DmMaterialStack,
    layer_id: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_clear_layer_filters", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_filters(layer_id, Vec::clear))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_rename_layer(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    name_utf8: *const u8,
    name_len: usize,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_rename_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || name_utf8.is_null() || name_len == 0 { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let Some(layer) = st.get_layer_mut(layer_id) else { return 0; };
    let bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
    if let Ok(s) = std::str::from_utf8(bytes) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            layer.name = trimmed.to_string();
            return 1;
        }
    }
    0
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_has_mask(stack: *const DmMaterialStack, layer_id: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_has_mask", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &(*stack).inner };
    st.get_layer(layer_id).map_or(0, |l| i32::from(l.mask.enabled))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_world_normal(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    dx: f32,
    dy: f32,
    dz: f32,
    balance: f32,
    contrast: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_world_normal", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::WorldNormalGenerator {
            direction: [dx, dy, dz],
            balance: balance.clamp(0.0, 1.0),
            contrast: contrast.clamp(0.01, 0.99),
        },
        dittomesh_core::LayerBlendMode::Normal,
        1.0,
    )))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_position(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    axis: u32,
    min_val: f32,
    max_val: f32,
    invert: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_position", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::PositionGenerator {
            axis: (axis as u8).min(2),
            min_val,
            max_val,
            invert: invert != 0,
        },
        dittomesh_core::LayerBlendMode::Normal,
        1.0,
    )))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_anchor(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    name_utf8: *const u8,
    name_len: usize,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_anchor", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let Some(layer) = st.get_layer_mut(layer_id) else { return 0; };
    if name_utf8.is_null() || name_len == 0 {
        layer.anchor_name = None;
    } else {
        let bytes = unsafe { slice::from_raw_parts(name_utf8, name_len) };
        layer.anchor_name = std::str::from_utf8(bytes).ok().map(|s| s.to_string());
    }
    st.mark_full_dirty();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_alpha(
    stack: *mut DmMaterialStack,
    width: u32,
    height: u32,
    data_ptr: *const f32,
    angle_rad: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_alpha", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.brush_angle_rad = angle_rad;
    if data_ptr.is_null() {
        // Sentinel `width == u32::MAX` rotates the cached brush alpha in O(1) without touching pixels.
        if width != u32::MAX {
            st.brush_alpha = None;
        }
    } else if width == 0 || height == 0 {
        st.brush_alpha = None;
    } else {
        let count = (width as usize).saturating_mul(height as usize);
        let incoming = unsafe { slice::from_raw_parts(data_ptr, count) };
        match &mut st.brush_alpha {
            Some(existing) if existing.width == width && existing.height == height && existing.data.len() == count => {
                // Skip heap alloc and dirty writes when only the brush angle changed between dabs.
                if existing.data.as_slice() != incoming {
                    std::sync::Arc::make_mut(existing).data.copy_from_slice(incoming);
                }
            }
            slot => {
                *slot = Some(std::sync::Arc::new(dittomesh_core::sculpt_b5_ext::BrushTextureStamp::new(
                    width,
                    height,
                    incoming.to_vec(),
                )));
            }
        }
    }
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_smudge(
    stack: *mut DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    layer_id: u32,
    px: f32,
    py: f32,
    pz: f32,
    cx: f32,
    cy: f32,
    cz: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_smudge", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let f = falloff_from_u32(falloff);
    unsafe { (*stack).inner.paint_3d_smudge_dab(mesh, layer_id, [px, py, pz], [cx, cy, cz], radius, strength, f) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_packed_png(
    stack: *const DmMaterialStack,
    preset_code: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_export_packed_png", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return std::ptr::null_mut(); }
    let tex = blended(stack).build_packed_export_tex(preset_code);
    let bytes = dittomesh_core::image_io::encode_png(&tex.flipped_v(), false, false);
    into_boxed_c_bytes(bytes, out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_connect_vertex_pairs(
    scene: *mut DmScene,
    mesh_id: u64,
) -> EditResult {
    catch_ffi_panic("dm_mesh_connect_vertex_pairs", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return EditResult::default(); }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return EditResult::default(); };
    mesh.connect_vertex_pairs()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_mask_sharpen(
    scene: *mut DmScene,
    mesh_id: u64,
    contrast: f32,
) -> u32 {
    catch_ffi_panic("dm_mesh_mask_sharpen", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.mask_sharpen(contrast)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_cloth_filter(
    scene: *mut DmScene,
    mesh_id: u64,
    force_kind: u32,
    strength: f32,
    substeps: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_cloth_filter", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let kind = match force_kind {
        1 => dittomesh_core::sculpt_filters::ClothForceKind::Inflate,
        2 => dittomesh_core::sculpt_filters::ClothForceKind::Expand,
        3 => dittomesh_core::sculpt_filters::ClothForceKind::Pinch,
        _ => dittomesh_core::sculpt_filters::ClothForceKind::Gravity,
    };
    let c = mesh.geom.aabb.center();
    let r = mesh.geom.aabb.extent().into_iter().fold(1.0f32, f32::max) * 2.0;
    mesh.cloth_sim_step(kind, c, [0.0, -1.0, 0.0], r, strength, substeps.clamp(1, 12))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_uv_mirror_selected(
    scene: *mut DmScene,
    mesh_id: u64,
    axis: u32,
) -> u32 {
    catch_ffi_panic("dm_uv_mirror_selected", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let (su, sv) = if axis == 1 { (1.0f32, -1.0f32) } else { (-1.0f32, 1.0f32) };
    let moved = mesh.uv_transform_selected(0.0, 0.0, 0.0, su, sv, true);
    if moved > 0 {
        return moved;
    }
    // When no UV island is explicitly selected, mirror all islands (matching uv_orient_selected UX).
    let tc = mesh.geom.tri_count();
    if tc == 0 { return 0; }
    let _ = mesh.uv_select_box(-1e6, -1e6, 1e6, 1e6, 0);
    mesh.uv_transform_selected(0.0, 0.0, 0.0, su, sv, true)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_sample_pbr_at_world(
    stack: *const DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    px: f32,
    py: f32,
    pz: f32,
    out_pbr6: *mut f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_sample_pbr_at_world", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() || out_pbr6.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack.cast_mut(), scene, mesh_id) }) else { return 0; };
    let Some(vals) = blended(stack).sample_pbr_at_world(mesh, [px, py, pz]) else { return 0; };
    unsafe { std::ptr::copy_nonoverlapping(vals.as_ptr(), out_pbr6, 6); }
    1
})
}

/// Moves the layer at index `from_idx` of `dm_mat_stack_layer_info` to the place of the one at `to_idx`, within the list that holds it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_move_layer(stack: *mut DmMaterialStack, from_idx: u32, to_idx: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_move_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    i32::from(unsafe { (*stack).inner.move_flat_layer(from_idx as usize, to_idx as usize) })
})
}

/// How many UV tiles the texture has across and up. Undo can change this without changing the size of the texture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_udim_grid(stack: *const DmMaterialStack, out_cols: *mut u32, out_rows: *mut u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_udim_grid", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_cols.is_null() || out_rows.is_null() { return 0; }
    let st = unsafe { &(*stack).inner };
    unsafe {
        *out_cols = st.udim_cols;
        *out_rows = st.udim_rows;
    }
    1
})
}

/// Puts a layer directly above (`above != 0`) or below another one, into the list that holds it: the stack itself or a group.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_place_layer(stack: *mut DmMaterialStack, layer_id: u32, target_id: u32, above: u32) -> i32 {
    catch_ffi_panic("dm_mat_stack_place_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    i32::from(unsafe { (*stack).inner.place_layer(layer_id, target_id, above != 0) })
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_load_png_into_paint_layer(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    channel_id: u32,
    png_bytes: *const u8,
    png_len: usize,
    srgb_to_linear: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_load_png_into_paint_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || png_bytes.is_null() || png_len == 0 { return 0; }
    let sl = unsafe { slice::from_raw_parts(png_bytes, png_len) };
    let tex = match dittomesh_core::image_io::decode_png(sl, srgb_to_linear != 0) {
        Ok(t) => { clear_last_error(); t }
        Err(e) => { set_last_error(format!("PNG decode failed: {e}")); return 0; }
    };
    i32::from(unsafe { (*stack).inner.load_tex_into_paint_layer(layer_id, channel_id, &tex) })
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_2d_dab(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    u: f32,
    v: f32,
    channel_mask: u32,
    r: f32, g: f32, b: f32, a: f32,
    metallic: f32, roughness: f32, height: f32,
    radius_uv: f32,
    strength: f32,
    falloff: u32,
    record_undo: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_2d_dab", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let brush = dittomesh_core::MultiChannelBrush {
        channels: dittomesh_core::PbrChannelMask(channel_mask),
        base_color: [r, g, b, a],
        metallic,
        roughness,
        height,
        emissive: st.brush_emissive,
        radius: radius_uv,
        strength,
        falloff: falloff_from_u32(falloff),
        symmetry: SymmetryFlags::NONE,
        front_face_normal: None,
        front_face_min_dot: 0.05,
    };
    st.paint_2d_dab(layer_id, u, v, brush, radius_uv, record_undo != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_channel_rgba8(
    stack: *const DmMaterialStack,
    channel_id: u32,
    srgb: u32,
    out_rgba8: *mut u8,
    out_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_pack_channel_rgba8", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_rgba8.is_null() { return 0; }
    let st = blended(stack);
    let Some(tex) = st.composite.channel(channel_id) else { return 0; };
    let packed = tex.pack_rgba8_dithered(srgb != 0, false);
    let n = packed.len().min(out_cap as usize);
    unsafe { std::ptr::copy_nonoverlapping(packed.as_ptr(), out_rgba8, n); }
    n as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_dirty_rect(
    stack: *const DmMaterialStack,
    out_rect4: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_dirty_rect", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_rect4.is_null() { return 0; }
    let Some(r) = (unsafe { (*stack).inner.dirty_rect }) else { return 0; };
    unsafe { std::ptr::copy_nonoverlapping(r.as_ptr(), out_rect4, 4); }
    1
})
}

// --- Multi-Object Native `.d3d` Binary Scene Archive ---

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_export_d3d(
    scene: *const DmScene,
    skel: *const DmSkeleton,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_scene_export_d3d", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return std::ptr::null_mut(); }
    let skel_ref = if skel.is_null() { None } else { Some(unsafe { &(*skel).inner }) };
    let bytes = dittomesh_core::io_d3d::export_d3d_scene(unsafe { &(*scene).inner }, skel_ref);
    into_boxed_c_bytes(bytes, out_len)
})
}

/// Imports a multi-object `.d3d` archive into `scene`. Writes loaded mesh IDs into `out_mesh_ids`
/// (up to `max_ids`) and returns total loaded mesh count (`0` on failure, check `dm_last_error`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_import_d3d(
    scene: *mut DmScene,
    bytes: *const u8,
    len: usize,
    out_mesh_ids: *mut u64,
    max_ids: u32,
    out_skel: *mut *mut DmSkeleton,
) -> u32 {
    catch_ffi_panic("dm_scene_import_d3d", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || bytes.is_null() || len == 0 {
        set_last_error("dm_scene_import_d3d: null scene or empty input");
        return 0;
    }
    let sl = unsafe { slice::from_raw_parts(bytes, len) };
    let (ids, skel) = match dittomesh_core::io_d3d::import_d3d_scene(unsafe { &mut (*scene).inner }, sl) {
        Ok(res) => { clear_last_error(); res }
        Err(e) => { set_last_error(format!(".d3d import failed: {e}")); return 0; }
    };
    if !out_skel.is_null() {
        let sk_ptr = skel.map(|s| Box::into_raw(Box::new(DmSkeleton::new(s)))).unwrap_or(std::ptr::null_mut());
        unsafe { *out_skel = sk_ptr; }
    }
    if !out_mesh_ids.is_null() && max_ids > 0 {
        let n = ids.len().min(max_ids as usize);
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), out_mesh_ids, n); }
    }
    ids.len() as u32
})
}

/// Serializes the given meshes and skeletons, in this order, into a `.d3d` archive. Null on failure, with the reason in
/// `dm_last_error`. Free the archive with `dm_bytes_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_export_project(
    scene: *const DmScene,
    mesh_ids: *const u64,
    mesh_count: u32,
    skeletons: *const *const DmSkeleton,
    skeleton_count: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_scene_export_project", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    if !out_len.is_null() { unsafe { *out_len = 0; } }
    let Some(scene) = (unsafe { scene.as_ref() }) else {
        set_last_error("dm_scene_export_project: null scene");
        return std::ptr::null_mut();
    };
    let ids = if mesh_ids.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(mesh_ids, mesh_count as usize) } };
    let skeletons = if skeletons.is_null() { &[][..] } else { unsafe { slice::from_raw_parts(skeletons, skeleton_count as usize) } };
    let meshes: Option<Vec<_>> = ids.iter().map(|&id| scene.inner.get(id)).collect();
    let skeletons: Option<Vec<_>> = skeletons.iter().map(|&skel| unsafe { skel.as_ref() }.map(|skel| &skel.inner)).collect();
    let (Some(meshes), Some(skeletons)) = (meshes, skeletons) else {
        set_last_error("dm_scene_export_project: a mesh or skeleton is missing");
        return std::ptr::null_mut();
    };
    into_boxed_c_bytes(dittomesh_core::io_d3d::export_d3d(&meshes, &skeletons), out_len)
})
}

/// Adds the meshes of a `.d3d` archive to `scene`, and returns how many there were, or -1 with the reason in
/// `dm_last_error`. They are the last ones that `dm_scene_mesh_ids` lists. `dm_scene_take_skeleton` hands out the skeletons.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_import_project(scene: *mut DmScene, bytes: *const u8, len: usize) -> i32 {
    catch_ffi_panic("dm_scene_import_project", -1, || {
    clear_last_error();
    let Some(scene) = (unsafe { scene.as_mut() }).filter(|_| !bytes.is_null() && len <= isize::MAX as usize) else {
        set_last_error("dm_scene_import_project: null scene or empty input");
        return -1;
    };
    match dittomesh_core::io_d3d::import_d3d(&mut scene.inner, unsafe { slice::from_raw_parts(bytes, len) }) {
        Ok((ids, skeletons)) => {
            scene.read_skeletons = skeletons.into();
            ids.len() as i32
        }
        Err(e) => {
            set_last_error(format!(".d3d import failed: {e}"));
            -1
        }
    }
})
}

/// The next skeleton that `dm_scene_import_project` read, in stored order, or null after the last one. The caller owns it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_scene_take_skeleton(scene: *mut DmScene) -> *mut DmSkeleton {
    catch_ffi_panic("dm_scene_take_skeleton", FfiFallback::ffi_fallback(), || {
    let skeleton = unsafe { scene.as_mut() }.and_then(|scene| scene.read_skeletons.pop_front());
    skeleton.map_or(std::ptr::null_mut(), |skeleton| Box::into_raw(Box::new(DmSkeleton::new(skeleton))))
})
}

// ============================================================================
// Face Groups, Multi-Tile UDIMs, Seamless UV Tiling & Crack-Free Displacement
// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_create_udim(
    tile_w: u32,
    tile_h: u32,
    udim_cols: u32,
    udim_rows: u32,
) -> *mut DmMaterialStack {
    catch_ffi_panic("dm_mat_stack_create_udim", FfiFallback::ffi_fallback(), || {
    Box::into_raw(Box::new(DmMaterialStack::holding(dittomesh_core::MaterialLayerStack::new_udim(tile_w, tile_h, udim_cols, udim_rows))))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_set_layer_uv_transform(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    proj_mode: u32,
    tiling: f32,
    offset_u: f32,
    offset_v: f32,
    rotation_rad: f32,
    triplanar_hardness: f32,
    tile_edge_blend: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_layer_uv_transform", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let mode = dittomesh_core::ProjectionMode::from_u32(proj_mode);
    i32::from(st.set_layer_uv_transform(
        layer_id,
        mode,
        tiling,
        offset_u,
        offset_v,
        rotation_rad,
        triplanar_hardness,
        tile_edge_blend,
    ))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_active_face_group(
    stack: *mut DmMaterialStack,
    enabled: u32,
    group_id: i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_active_face_group", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.active_face_group = if enabled != 0 { Some(group_id) } else { None };
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_seam_blend(
    stack: *mut DmMaterialStack,
    seam_blend_px: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_seam_blend", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.seam_blend_px = seam_blend_px.min(8);
    st.mark_full_dirty();
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_height_strength(stack: *const DmMaterialStack) -> f32 {
    catch_ffi_panic("dm_mat_stack_height_strength", 0.0, || {
        if stack.is_null() { 0.0 } else { unsafe { (*stack).inner.height_normal_strength } }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_height_strength(stack: *mut DmMaterialStack, strength: f32) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_height_strength", FfiFallback::ffi_fallback(), || {
        if stack.is_null() {
            return 0;
        }
        i32::from(unsafe { (*stack).inner.set_height_normal_strength(strength) })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_face_group(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    group_id: i32,
    feather_px: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_face_group", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::FaceGroupSelect { group_id, feather_px },
        dittomesh_core::LayerBlendMode::Normal,
        1.0,
    )))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_displace_mesh(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    strength: f32,
    midlevel: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_displace_mesh", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    st.sync_uv_gutter(mesh);
    if st.dirty_rect.is_some() {
        st.evaluate_dirty();
    }
    st.displace_mesh_from_height(mesh, strength, midlevel)
})
}

/// `dm_mat_stack_displace_mesh` for a mesh with several stacks, each with the material that it belongs to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_displace_by_stacks(
    scene: *mut DmScene,
    mesh_id: u64,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    strength: f32,
    midlevel: f32,
) -> u32 {
    catch_ffi_panic("dm_mesh_displace_by_stacks", FfiFallback::ffi_fallback(), || {
        if scene.is_null() { return 0; }
        let mut stacks = unsafe { stacks_in(stacks, stack_count) };
        for stack in &mut stacks {
            let stack = &raw mut **stack;
            let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
            unsafe { (*stack).inner.sync_uv_gutter(mesh) };
        }
        let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
        dittomesh_core::material_layers::displace_mesh_from_heights(&shown(&mut stacks), mesh, strength, midlevel)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_udim_tile_png(
    stack: *const DmMaterialStack,
    channel_code: u32,
    tile_u: u32,
    tile_v: u32,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {
    catch_ffi_panic("dm_mat_stack_export_udim_tile_png", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = blended(stack);
    let Some(mut tex) = st.extract_udim_tile_tex(channel_code, tile_u, tile_v) else { return 0; };
    if channel_code == 4 && st.normal_flip_green {
        for px in &mut tex.data { px[1] = 1.0 - px[1]; }
    }
    if channel_code == 6 {
        tex = st.fit_glow(tex);
    }
    let srgb = channel_code == 0 || channel_code == 6;
    let bytes = dittomesh_core::image_io::encode_png(&tex.flipped_v(), channel_code == 7, srgb);
    if !out_ptr.is_null() && out_cap >= bytes.len() {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_ptr, bytes.len()); }
    }
    bytes.len()
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_detect_udim_grid(
    scene: *const DmScene,
    mesh_id: u64,
    out_cols: *mut u32,
    out_rows: *mut u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_detect_udim_grid", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let (cols, rows) = mesh.detect_udim_grid();
    if !out_cols.is_null() { unsafe { *out_cols = cols; } }
    if !out_rows.is_null() { unsafe { *out_rows = rows; } }
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_assign_face_group_from_selection(
    scene: *mut DmScene,
    mesh_id: u64,
    group_id: i32,
    out_assigned_id: *mut i32,
) -> u32 {
    catch_ffi_panic("dm_mesh_assign_face_group_from_selection", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let (assigned_id, count) = mesh.assign_face_group_from_selection(group_id);
    if !out_assigned_id.is_null() { unsafe { *out_assigned_id = assigned_id; } }
    count
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_list_face_groups(
    scene: *const DmScene,
    mesh_id: u64,
    out_ids: *mut i32,
    out_counts: *mut u32,
    cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_list_face_groups", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let groups = mesh.list_face_groups();
    if !out_ids.is_null() && !out_counts.is_null() && cap > 0 {
        let n = groups.len().min(cap as usize);
        for (i, &(gid, cnt)) in groups.iter().take(n).enumerate() {
            unsafe {
                *out_ids.add(i) = gid;
                *out_counts.add(i) = cnt;
            }
        }
    }
    groups.len() as u32
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_select_face_group(
    scene: *mut DmScene,
    mesh_id: u64,
    group_id: i32,
    additive: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_select_face_group", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    mesh.select_face_group(group_id, additive != 0)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_face_group_at_tri(
    scene: *const DmScene,
    mesh_id: u64,
    tri_index: u32,
) -> i32 {
    catch_ffi_panic("dm_mesh_face_group_at_tri", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    mesh.face_group_at_tri(tri_index as usize)
})
}

/// Counts the triangles of a face group, and writes the corners of at most `max_tris` of them to `out_verts` unless it is null:
/// seven floats a corner, the position and then `rgba`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_face_group_fill(
    scene: *const DmScene,
    mesh_id: u64,
    group_id: i32,
    rgba: *const f32,
    out_verts: *mut f32,
    max_tris: u32,
) -> u32 {
    catch_ffi_panic("dm_mesh_face_group_fill", FfiFallback::ffi_fallback(), || {
    if scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else { return 0; };
    let colour = if rgba.is_null() { [1.0; 4] } else { unsafe { *rgba.cast::<[f32; 4]>() } };
    let len = max_tris as usize * dittomesh_core::face_sets::FILL_FLOATS;
    let out = (!out_verts.is_null()).then(|| unsafe { std::slice::from_raw_parts_mut(out_verts, len) });
    mesh.face_group_fill(group_id, colour, out) as u32
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_2d_udim(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    u: f32,
    v: f32,
    channel_mask: u32,
    r: f32,
    g: f32,
    b: f32,
    metallic: f32,
    roughness: f32,
    height: f32,
    radius_uv: f32,
    strength: f32,
    falloff: u32,
    eraser: u32,
    paint_mask: u32,
    mask_value: f32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_2d_udim", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    let brush = dittomesh_core::MultiChannelBrush {
        channels: dittomesh_core::PbrChannelMask(channel_mask),
        base_color: [r, g, b, 1.0],
        metallic,
        roughness,
        height,
        emissive: st.brush_emissive,
        strength,
        falloff: match falloff {
            1 => dittomesh_core::FalloffCurve::Sphere,
            2 => dittomesh_core::FalloffCurve::Root,
            3 => dittomesh_core::FalloffCurve::Sharp,
            4 => dittomesh_core::FalloffCurve::Linear,
            5 => dittomesh_core::FalloffCurve::Constant,
            _ => dittomesh_core::FalloffCurve::Smooth,
        },
        ..Default::default()
    };
    st.paint_2d_udim_dab(layer_id, u, v, brush, radius_uv, eraser != 0, paint_mask != 0, mask_value)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_reproject_strokes(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    new_tile_w: u32,
    new_tile_h: u32,
    new_cols: u32,
    new_rows: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_reproject_strokes", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { (*scene).inner.get_mut(mesh_id) }) else { return 0; };
    let stack = unsafe { &mut *stack };
    let mut layers = dittomesh_core::SlotPaint { slot: stack.slot, stack: &mut stack.inner };
    layers.reproject_strokes(mesh, (new_tile_w, new_tile_h), (new_cols, new_rows))
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_emissive(
    stack: *mut DmMaterialStack,
    r: f32,
    g: f32,
    b: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_emissive", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.brush_emissive = [r.max(0.0), g.max(0.0), b.max(0.0)];
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_front_face(
    stack: *mut DmMaterialStack,
    enabled: i32,
    nx: f32,
    ny: f32,
    nz: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_front_face", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    if enabled == 0 {
        st.brush_front_face = None;
    } else {
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        st.brush_front_face = if len > 1e-6 {
            Some([nx / len, ny / len, nz / len])
        } else {
            None
        };
    }
    1
})
}

/// The angle for `dm_mat_stack_set_brush_alpha` that points the top of the tip along `(dx, dy, dz)` for a dab at `(x, y, z)`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_brush_path_angle(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    x: f32,
    y: f32,
    z: f32,
    dx: f32,
    dy: f32,
    dz: f32,
    radius: f32,
) -> f32 {
    catch_ffi_panic("dm_mat_stack_brush_path_angle", FfiFallback::ffi_fallback(), || {
        if stack.is_null() || scene.is_null() {
            return 0.0;
        }
        let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0.0 };
        mesh.ensure_ray_bvh();
        unsafe { &(*stack).inner }.path_angle(mesh, [x, y, z], [dx, dy, dz], radius)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_hardness(stack: *mut DmMaterialStack, hardness: f32) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_hardness", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.brush_falloff_hardness = hardness.clamp(0.0, 1.0);
    1
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_set_brush_symmetry_frame(
    stack: *mut DmMaterialStack,
    ox: f32,
    oy: f32,
    oz: f32,
    radial_count: u32,
    radial_axis: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_set_brush_symmetry_frame", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let st = unsafe { &mut (*stack).inner };
    st.brush_sym_origin = [ox, oy, oz];
    st.brush_radial_count = radial_count.clamp(1, 16);
    st.brush_radial_axis = radial_axis;
    1
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_material_ribbon(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    layer_id: u32,
    points_xyz: *const f32,
    point_count: u32,
    channel_mask: u32,
    r: f32,
    g: f32,
    b: f32,
    a: f32,
    metallic: f32,
    roughness: f32,
    height: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
    symmetry: u32,
    sym_ox: f32,
    sym_oy: f32,
    sym_oz: f32,
    radial_count: u32,
    radial_axis: u32,
    eraser: u32,
    tiling: f32,
    tex_w: u32,
    tex_h: u32,
    base_argb: *const i32,
    aorm_argb: *const i32,
    emissive_argb: *const i32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_material_ribbon", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() || points_xyz.is_null() || point_count == 0 {
        return 0;
    }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0; };
    mesh.ensure_ray_bvh();
    let n = (point_count as usize).min(256);
    let pts = unsafe { std::slice::from_raw_parts(points_xyz.cast::<[f32; 3]>(), n) };
    let stamp = unsafe {
        cached_brush_stamp_from_argb_ptrs(&mut *stack, tex_w, tex_h, base_argb, aorm_argb, emissive_argb)
    };
    let st = unsafe { &mut (*stack).inner };
    st.paint_3d_material_ribbon_stamped(
        mesh,
        layer_id,
        pts,
        dittomesh_core::MultiChannelBrush {
            channels: dittomesh_core::PbrChannelMask(channel_mask),
            base_color: [r, g, b, a],
            metallic,
            roughness,
            height,
            emissive: st.brush_emissive,
            radius,
            strength,
            falloff: falloff_from_u32(falloff),
            symmetry: SymmetryFlags(symmetry),
            ..Default::default()
        },
        stamp.as_ref(),
        tiling,
        [sym_ox, sym_oy, sym_oz],
        radial_count,
        radial_axis,
        eraser != 0,
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_mask_3d_ribbon(
    stack: *mut DmMaterialStack,
    scene: *mut DmScene,
    mesh_id: u64,
    layer_id: u32,
    points_xyz: *const f32,
    point_count: u32,
    target_value: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
    symmetry: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_mask_3d_ribbon", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() || points_xyz.is_null() || point_count == 0 {
        return 0;
    }
    let Some(mesh) = (unsafe { surface_of_mut(stack, scene, mesh_id) }) else { return 0; };
    mesh.ensure_ray_bvh();
    let st = unsafe { &mut (*stack).inner };
    let n = (point_count as usize).min(256);
    let pts = unsafe { std::slice::from_raw_parts(points_xyz.cast::<[f32; 3]>(), n) };
    st.paint_mask_3d_ribbon(
        mesh,
        layer_id,
        pts,
        target_value,
        radius,
        strength,
        falloff_from_u32(falloff),
        SymmetryFlags(symmetry),
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_pack_dirty_pbr_tiles_argb_flipped(
    stack: *mut DmMaterialStack,
    out_base_argb: *mut i32,
    out_aorm_argb: *mut i32,
    out_normal_argb: *mut i32,
    out_emissive_argb: *mut i32,
    pixel_cap: u32,
    full_repack: i32,
    out_rects_xywh: *mut i32,
    max_rects: u32,
    out_channel_mask: *mut i32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_pack_dirty_pbr_tiles_argb_flipped", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_base_argb.is_null() || out_aorm_argb.is_null() || out_rects_xywh.is_null() || max_rects == 0 {
        return 0;
    }
    let st = unsafe { &mut (*stack).inner };
    let cap = pixel_cap as usize;
    let base_s = unsafe { std::slice::from_raw_parts_mut(out_base_argb as *mut u32, cap) };
    let aorm_s = unsafe { std::slice::from_raw_parts_mut(out_aorm_argb as *mut u32, cap) };
    let nrm_s = if out_normal_argb.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_normal_argb as *mut u32, cap) })
    };
    let em_s = if out_emissive_argb.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_emissive_argb as *mut u32, cap) })
    };
    let mr = (max_rects as usize).min(256);
    let mut rects_buf = [[0u32; 4]; 256];
    let (cnt, ch_mask) = st.pack_dirty_pbr_tiles_argb_flipped(
        base_s,
        aorm_s,
        nrm_s,
        em_s,
        &mut rects_buf[..mr],
        full_repack != 0,
    );
    let out_r = unsafe { std::slice::from_raw_parts_mut(out_rects_xywh, (cnt as usize) * 4) };
    for i in 0..(cnt as usize) {
        out_r[i * 4] = rects_buf[i][0] as i32;
        out_r[i * 4 + 1] = rects_buf[i][1] as i32;
        out_r[i * 4 + 2] = rects_buf[i][2] as i32;
        out_r[i * 4 + 3] = rects_buf[i][3] as i32;
    }
    if !out_channel_mask.is_null() {
        unsafe { *out_channel_mask = ch_mask as i32; }
    }
    cnt as i32
})
}

/// Packs OpenPBR secondary-lobe custom channels (`Coat`, `Coat Roughness`, `Sheen`/`Fuzz`, `Subsurface`)
/// into `out_openpbr_argb` (`A=subsurface, R=coat, G=coat_roughness, B=fuzz`) over the dirty `rects_xywh`
/// returned by `dm_mat_stack_pack_dirty_pbr_tiles_argb_flipped`, and writes `Opacity` into `out_base_argb`'s alpha.
/// Returns `1` if any OpenPBR secondary-lobe channel is active, `0` otherwise.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_custom_channel_argb_flipped(
    stack: *const DmMaterialStack,
    name: *const std::ffi::c_char,
    out_argb: *mut i32,
    pixel_cap: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_pack_custom_channel_argb_flipped", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || name.is_null() || out_argb.is_null() || pixel_cap == 0 {
        return 0;
    }
    let Ok(cname) = (unsafe { std::ffi::CStr::from_ptr(name) }).to_str() else {
        return 0;
    };
    let st = blended(stack);
    let out_s = unsafe { std::slice::from_raw_parts_mut(out_argb as *mut u32, pixel_cap as usize) };
    if st.pack_custom_channel_argb_flipped(cname, out_s) { 1 } else { 0 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_pack_openpbr_lobes_argb_flipped(
    stack: *const DmMaterialStack,
    out_openpbr_argb: *mut i32,
    out_base_argb: *mut i32,
    pixel_cap: u32,
    rects_xywh: *const i32,
    rect_count: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_pack_openpbr_lobes_argb_flipped", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_openpbr_argb.is_null() || rects_xywh.is_null() || rect_count == 0 {
        return 0;
    }
    let st = blended(stack);
    let cap = pixel_cap as usize;
    let lobe_s = unsafe { std::slice::from_raw_parts_mut(out_openpbr_argb as *mut u32, cap) };
    let base_s = if out_base_argb.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts_mut(out_base_argb as *mut u32, cap) })
    };
    let rc = (rect_count as usize).min(256);
    let raw_r = unsafe { std::slice::from_raw_parts(rects_xywh, rc * 4) };
    let mut rects = [[0u32; 4]; 256];
    let mut n_rects = 0usize;
    for i in 0..rc {
        let x = raw_r[i * 4].max(0) as u32;
        let y = raw_r[i * 4 + 1].max(0) as u32;
        let rw = raw_r[i * 4 + 2].max(0) as u32;
        let rh = raw_r[i * 4 + 3].max(0) as u32;
        if rw > 0 && rh > 0 {
            // Convert Y-flipped output rect back to stack Y coordinates.
            let sy1 = st.height.saturating_sub(y);
            let sy0 = sy1.saturating_sub(rh);
            rects[n_rects] = [x, sy0, (x + rw).min(st.width), sy1];
            n_rects += 1;
        }
    }
    i32::from(st.pack_openpbr_lobes_argb_flipped(lobe_s, base_s, &rects[..n_rects]))
})
}

/// Exports the composited MaterialLayerStack as a MaterialX v1.39 `<open_pbr_surface>` (`.mtlx`) UTF-8 XML buffer.
/// Caller frees the returned buffer with `dm_free_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_export_mtlx(
    stack: *const DmMaterialStack,
    material_name: *const std::ffi::c_char,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_export_mtlx", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || out_len.is_null() {
        return std::ptr::null_mut();
    }
    let st = blended(stack);
    let name = if material_name.is_null() {
        "OpenPBR_Material"
    } else {
        unsafe { std::ffi::CStr::from_ptr(material_name) }.to_str().unwrap_or("OpenPBR_Material")
    };
    let desc = dittomesh_core::io_scene::OpenPbrMaterialDesc::from_pbr_set(name, &st.composite.to_pbr());
    let xml = dittomesh_core::io_scene::export_openpbr_materialx(&desc);
    into_boxed_c_bytes(xml.into_bytes(), out_len)
})
}

/// Exports `mesh_id` (optionally painted via `stack`) as a Bambu Studio-compatible multi-color `.3mf` ZIP archive.
/// Writes `paint_color` MMU segmentation codes, `<m:colorgroup>`, `Metadata/project_settings.config`
/// (`filament_colour`), and `Metadata/model_settings.config`. Caller frees returned bytes via `dm_free_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mesh_export_3mf(
    scene: *const DmScene,
    mesh_id: u64,
    stack: *const DmMaterialStack,
    model_name: *const std::ffi::c_char,
    max_colors: u32,
    scale_to_mm: f32,
    max_subdiv: u32,
    out_len: *mut usize,
) -> *mut u8 {
    unsafe {
        dm_mesh_export_3mf_with_mode(
            scene,
            mesh_id,
            stack,
            model_name,
            max_colors,
            scale_to_mm,
            max_subdiv,
            dittomesh_core::export_3mf::ThreeMfPaintMethod::BambuPaint as u32,
            out_len,
        )
    }
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_export_3mf_with_mode(
    scene: *const DmScene,
    mesh_id: u64,
    stack: *const DmMaterialStack,
    model_name: *const std::ffi::c_char,
    max_colors: u32,
    scale_to_mm: f32,
    max_subdiv: u32,
    paint_mode: u32,
    out_len: *mut usize,
) -> *mut u8 {
    let stack = stack.cast_mut();
    unsafe {
        dm_mesh_export_3mf_with_stacks(scene, mesh_id, &raw const stack, 1, model_name, max_colors, scale_to_mm, max_subdiv, paint_mode, out_len)
    }
}

/// `dm_mesh_export_3mf_with_mode` for a mesh with several stacks, each with the material that it belongs to.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mesh_export_3mf_with_stacks(
    scene: *const DmScene,
    mesh_id: u64,
    stacks: *const *mut DmMaterialStack,
    stack_count: u32,
    model_name: *const std::ffi::c_char,
    max_colors: u32,
    scale_to_mm: f32,
    max_subdiv: u32,
    paint_mode: u32,
    out_len: *mut usize,
) -> *mut u8 {
    catch_ffi_panic("dm_mesh_export_3mf_with_mode", FfiFallback::ffi_fallback(), || {
    if scene.is_null() || out_len.is_null() {
        return std::ptr::null_mut();
    }
    let Some(mesh) = (unsafe { (*scene).inner.get(mesh_id) }) else {
        return std::ptr::null_mut();
    };
    let mut stacks = unsafe { stacks_in(stacks, stack_count) };
    let name = if model_name.is_null() {
        mesh.name.clone()
    } else {
        unsafe { std::ffi::CStr::from_ptr(model_name) }
            .to_str()
            .unwrap_or(&mesh.name)
            .to_string()
    };
    let opts = dittomesh_core::export_3mf::ThreeMfExportOptions {
        max_colors: if max_colors == 0 { 8 } else { max_colors },
        scale_to_mm: if scale_to_mm > 0.0 { scale_to_mm } else { 1000.0 },
        max_subdiv,
        model_name: name,
        paint_method: dittomesh_core::export_3mf::ThreeMfPaintMethod::from_u32(paint_mode),
    };
    let bytes = dittomesh_core::export_3mf::export_3mf_with_stacks(&exported(mesh), &shown(&mut stacks), &opts).bytes;
    into_boxed_c_bytes(bytes, out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_stroke_count(stack: *const DmMaterialStack) -> u32 {
    catch_ffi_panic("dm_mat_stack_stroke_count", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    unsafe { (*stack).inner.stroke_count() as u32 }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_layer_hierarchy(
    stack: *const DmMaterialStack,
    idx: u32,
    out_depth: *mut u32,
    out_parent_id: *mut u32,
    out_anchor_utf8: *mut u8,
    anchor_cap: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_layer_hierarchy", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let Some((layer, depth, parent_id)) = unsafe { &(*stack).inner }.flat_layer_at(idx as usize) else {
        return 0;
    };
    if !out_depth.is_null() { unsafe { *out_depth = depth; } }
    if !out_parent_id.is_null() { unsafe { *out_parent_id = parent_id; } }
    match layer.anchor_name.as_deref() {
        Some(anchor) => unsafe { copy_utf8_to_c(anchor, out_anchor_utf8, anchor_cap) },
        None => 0,
    }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_add_group_layer(
    stack: *mut DmMaterialStack,
    name_utf8: *const u8,
    name_len: usize,
    pass_through: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_add_group_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    let name = if !name_utf8.is_null() && name_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(name_utf8, name_len) };
        String::from_utf8_lossy(bytes).trim().to_string()
    } else {
        "Group".to_string()
    };
    unsafe { (*stack).inner.add_group_layer(if name.is_empty() { "Group".into() } else { name }, Vec::new(), pass_through != 0) }
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_group_move_layer(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    group_id: u32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_group_move_layer", FfiFallback::ffi_fallback(), || {
    if stack.is_null() { return 0; }
    i32::from(unsafe { (*stack).inner.move_layer_into_group(layer_id, group_id) })
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_add_mask_anchor_ref(
    stack: *mut DmMaterialStack,
    layer_id: u32,
    anchor_utf8: *const u8,
    anchor_len: usize,
    channel_code: u32,
    levels_lo: f32,
    levels_hi: f32,
    invert: u32,
    blend_mode: u32,
    opacity: f32,
) -> i32 {
    catch_ffi_panic("dm_mat_stack_add_mask_anchor_ref", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || anchor_utf8.is_null() || anchor_len == 0 { return 0; }
    let bytes = unsafe { std::slice::from_raw_parts(anchor_utf8, anchor_len) };
    let Ok(name) = std::str::from_utf8(bytes) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let channel = match channel_code {
        1 => dittomesh_core::AnchorChannel::BaseColor,
        2 => dittomesh_core::AnchorChannel::Height,
        3 => dittomesh_core::AnchorChannel::Roughness,
        4 => dittomesh_core::AnchorChannel::Metallic,
        _ => dittomesh_core::AnchorChannel::Mask,
    };
    i32::from(st.edit_layer_mask(layer_id, |mask| mask.push_effect(
        dittomesh_core::MaskEffectOp::AnchorRef {
            anchor_name: name.to_string(),
            channel,
            levels_lo,
            levels_hi,
            invert: invert != 0,
        },
        dittomesh_core::LayerBlendMode::from_u32(blend_mode),
        opacity.clamp(0.0, 1.0),
    )))
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_clone(
    stack: *mut DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    layer_id: u32,
    sx: f32, sy: f32, sz: f32,
    dx: f32, dy: f32, dz: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
    symmetry_mask: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_clone", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let sym = dittomesh_core::SymmetryFlags(symmetry_mask);
    let sym_origin = st.brush_sym_origin;
    let radial_count = st.brush_radial_count;
    let radial_axis = st.brush_radial_axis;
    st.paint_3d_clone_dab(
        mesh,
        layer_id,
        [sx, sy, sz],
        [dx, dy, dz],
        radius,
        strength,
        falloff_from_u32(falloff),
        sym,
        sym_origin,
        radial_count,
        radial_axis,
    )
})
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dm_mat_stack_paint_3d_stencil(
    stack: *mut DmMaterialStack,
    scene: *const DmScene,
    mesh_id: u64,
    layer_id: u32,
    cx: f32, cy: f32, cz: f32,
    rx: f32, ry: f32, rz: f32,
    ux: f32, uy: f32, uz: f32,
    stencil_scale: f32,
    stencil_angle_rad: f32,
    pattern_code: u32,
    stencil_w: u32,
    stencil_h: u32,
    stencil_rgba: *const u8,
    channel_mask: u32,
    r: f32, g: f32, b: f32,
    metallic: f32,
    roughness: f32,
    height: f32,
    radius: f32,
    strength: f32,
    falloff: u32,
    symmetry_mask: u32,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_paint_3d_stencil", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || scene.is_null() { return 0; }
    let Some(mesh) = (unsafe { surface_of(stack, scene, mesh_id) }) else { return 0; };
    let st = unsafe { &mut (*stack).inner };
    let rgba_slice = if !stencil_rgba.is_null() && stencil_w > 0 && stencil_h > 0 {
        let len = (stencil_w as usize)
            .saturating_mul(stencil_h as usize)
            .saturating_mul(4);
        Some(unsafe { std::slice::from_raw_parts(stencil_rgba, len) })
    } else {
        None
    };
    let brush = dittomesh_core::MultiChannelBrush {
        channels: dittomesh_core::PbrChannelMask(channel_mask),
        base_color: [r, g, b, 1.0],
        metallic,
        roughness,
        height,
        emissive: st.brush_emissive,
        radius,
        strength,
        falloff: falloff_from_u32(falloff),
        symmetry: dittomesh_core::SymmetryFlags(symmetry_mask),
        front_face_normal: st.brush_front_face,
        front_face_min_dot: 0.05,
    };
    st.paint_3d_stencil_dab(
        mesh,
        layer_id,
        [cx, cy, cz],
        [rx, ry, rz],
        [ux, uy, uz],
        stencil_scale,
        stencil_angle_rad,
        pattern_code,
        stencil_w,
        stencil_h,
        rgba_slice,
        brush,
    )
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_import_mtlx(
    stack: *mut DmMaterialStack,
    xml_utf8: *const u8,
    xml_len: usize,
) -> u32 {
    catch_ffi_panic("dm_mat_stack_import_mtlx", FfiFallback::ffi_fallback(), || {
    if stack.is_null() || xml_utf8.is_null() || xml_len == 0 { return 0; }
    let bytes = unsafe { std::slice::from_raw_parts(xml_utf8, xml_len) };
    let Ok(xml) = std::str::from_utf8(bytes) else { return 0; };
    unsafe { (*stack).inner.import_openpbr_materialx_layer(xml).unwrap_or(0) }
})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_keeps_the_given_meshes_and_every_skeleton() {
        unsafe {
            let scene = dm_scene_create();
            let ids = [(); 3].map(|()| dm_mesh_create_sculpt_grid(scene, 2.0, 2.0, 4, 4));
            assert_eq!(dm_mesh_set_visible(scene, ids[0], 0), 1);
            assert_eq!(dm_sculpt_layer_add(scene, ids[0], b"Pores".as_ptr(), 5), 0);
            dm_sculpt_layer_set_strength(scene, ids[0], 0, 0.5);
            dm_sculpt_layer_set_muted(scene, ids[0], 0, 1);
            let skeletons = [dm_skeleton_create(), dm_skeleton_create()];
            dm_skeleton_add_bone(skeletons[1], -1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
            let kept = [ids[2], ids[0]];
            let given = skeletons.map(<*mut _>::cast_const);
            let mut len = 0;
            let bytes = dm_scene_export_project(scene, kept.as_ptr(), 2, given.as_ptr(), 2, &mut len);
            assert!(!bytes.is_null());

            let opened = dm_scene_create();
            assert_eq!(dm_scene_import_project(opened, bytes, len), 2);
            let mut loaded = [0u64; 2];
            assert_eq!(dm_scene_mesh_ids(opened, loaded.as_mut_ptr(), 2), 2);
            assert_eq!(loaded.map(|id| dm_mesh_get_visible(opened, id)), [1, 0]);
            assert_eq!(loaded.map(|id| dm_sculpt_layer_count(opened, id)), [0, 1]);
            assert_eq!(dm_sculpt_layer_active(opened, loaded[0]), -1);
            assert_eq!(dm_sculpt_layer_active(opened, loaded[1]), 0);
            let (mut strength, mut muted, mut name) = (0.0, 0, [0u8; 8]);
            assert_eq!(dm_sculpt_layer_get(opened, loaded[1], 0, &mut strength, &mut muted), 1);
            assert_eq!((strength, muted), (0.5, 1));
            assert_eq!(dm_sculpt_layer_name(opened, loaded[1], 0, name.as_mut_ptr(), 8), 5);
            assert_eq!(&name[..5], b"Pores");
            for (from, bones) in skeletons.into_iter().zip([0, 1]) {
                let taken = dm_scene_take_skeleton(opened);
                assert_eq!(dm_skeleton_bone_count(taken), bones);
                dm_skeleton_destroy(taken);
                dm_skeleton_destroy(from);
            }
            assert!(dm_scene_take_skeleton(opened).is_null());

            assert_eq!(dm_scene_import_project(opened, bytes, len - 1), -1);
            assert_eq!(dm_scene_mesh_count(opened), 2);
            assert!(dm_scene_export_project(scene, [99].as_ptr(), 1, std::ptr::null(), 0, &mut len).is_null());
            dm_scene_destroy(opened);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn the_dyntopo_refine_setting_refuses_a_value_it_does_not_know() {
        let before = dm_dyntopo_refine();
        assert!(before <= 1);
        assert_eq!(dm_set_dyntopo_refine(7), 0);
        assert_eq!(dm_dyntopo_refine(), before, "a refused value changes nothing");
        assert_eq!(dm_set_dyntopo_refine(before), 1);
        assert_eq!(dm_dyntopo_refine(), before);
    }

    #[test]
    fn ffi_zero_copy_sculpt_and_render_view_roundtrip() {
        unsafe {
            assert_eq!(dm_abi_version(), 1);
            assert_eq!(dm_zig_version(), 1);

            let scene = dm_scene_create();
            let id = dm_mesh_create_sculpt_grid(scene, 2.0, 2.0, 32, 32);
            assert_ne!(id, DM_INVALID_MESH_ID);
            assert_eq!(dm_mesh_set_mode(scene, id, 2), 1);

            let mut view = std::mem::zeroed::<DmRenderView>();
            assert_eq!(dm_mesh_sync_render_view(scene, id, &mut view), 1);
            assert_eq!(view.vertex_count, 33 * 33);
            assert_eq!(view.tri_count, 32 * 32 * 2);
            assert!(!view.moonshine_vertices.is_null());
            assert_eq!(dm_mesh_clear_gpu_dirty_ranges(scene, id), 1);

            let hit = dm_mesh_raycast(scene, id, 0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 20.0);
            assert_eq!(hit.hit, 1);
            assert!((hit.t - 5.0).abs() < 1e-3);

            let params = DmBrushParams {
                kind: 0,
                falloff: 0,
                radius: 0.4,
                strength: 0.2,
                secondary: 0.5,
                invert: 0,
                symmetry: 0,
                radial_x: 1,
                radial_y: 1,
                radial_z: 1,
            };
            dm_sculpt_begin_stroke(scene, id, 0, hit.pos_x, hit.pos_y, hit.pos_z);
            let dab = dm_sculpt_dab(scene, id, hit.pos_x, hit.pos_y, hit.pos_z, 0.0, 1.0, 0.0, &params);
            dm_sculpt_end_stroke(scene, id);
            assert!(dab.modified_vertices > 10);

            assert_eq!(dm_mesh_sync_render_view(scene, id, &mut view), 1);
            assert!(view.dirty_range_count >= 1);
            assert_eq!(dm_mesh_undo(scene, id), 1);
            assert_eq!(dm_mesh_redo(scene, id), 1);

            // Verify Paint, 3D UDIM Texture Paint, Weight Paint & SLIM/UDIM UV over C ABI!
            assert!(dm_uv_unwrap_slim(scene, id, 3, 0.02) >= 1);
            assert!(dm_uv_unwrap_pelt(scene, id, 4, 0.02, 0.25) >= 1);
            assert!(dm_uv_pack_udim(scene, id, 2, 0.02) >= 1);
            assert!(dm_paint_vertex_dab(scene, id, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0, 0, 0, 1.0, 0.2, 0.1, 1.0, 0.6, 1.0, 0) > 5);
            let tex = dm_texture_set_create(64, 64, 0.0, 0.0, 0.0, 1.0);
            assert!(dm_paint_texture_3d_dab(scene, id, tex, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0, 0, 0, 0.1, 0.9, 0.2, 1.0, 0.6, 1.0, 0) > 10);
            assert_eq!(dm_paint_texture_dilate_seams(scene, id, tex, 2), 1);
            dm_texture_set_destroy(tex);
            assert!(dm_weight_paint_dab(scene, id, 0.3, 0.0, 0.0, 0.0, 1.0, 0.0, 0, 1, 0, 0, 0, 1.0, 0.6, 1.0, 1, 1) > 5);
            assert!(dm_weight_normalize_all(scene, id, -1) > 0);

            // Verify Skeleton FK/IK/Limits/Floor/B-Bones/Envelope/SIMD Skin over C ABI!
            let skel = dm_skeleton_create();
            let b0 = dm_skeleton_add_bone(skel, -1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
            let b1 = dm_skeleton_add_bone(skel, b0 as i32, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0);
            assert_eq!(dm_skeleton_set_ik_limits(skel, b1, 0, 7, -1.5, -1.5, -1.5, 1.5, 1.5, 1.5, 0.0, 0.0, 0.0), 1);
            assert_eq!(dm_skeleton_add_ik_constraint(skel, b1, 0.8, 1.4, 0.0, 0, 0.0, 0.0, 0.0, 2, 10, 0, 1.0), 1);
            assert_eq!(dm_skeleton_add_floor_constraint(skel, b0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0), 1);
            assert_eq!(dm_skeleton_set_bbone(skel, b0, 4, 0.1, 0.0, 0.1, 0.0, 1.0, 1.0), 1);
            assert!(dm_skeleton_recalculate_roll(skel, 4, 0.0, 0.0, 0.0) >= 2);
            assert_eq!(dm_skeleton_compute_envelope_weights(skel, scene, id), 1);
            assert_eq!(dm_skeleton_compute_heat_weights(skel, scene, id, 6), 1);
            assert_eq!(dm_skeleton_deform_bbones(skel, scene, id), 1);
            assert_eq!(dm_skeleton_evaluate_and_skin(skel, scene, id, 1), 1);
            dm_skeleton_destroy(skel);

            // Verify Substance Designer DmMaterialGraph + Substance Painter DmMaterialStack over C ABI!
            let mg = dm_mat_graph_create();
            let n_tiles = dm_mat_graph_add_tile_generator(mg, 4, 4, 0.5, 0.08, 0.08, 0.05, 0.1, 0.0, 1);
            let n_ff = dm_mat_graph_add_flood_fill(mg, n_tiles, 0.5);
            let n_ffr = dm_mat_graph_add_flood_fill_random(mg, n_ff, 1, 7);
            let n_dist = dm_mat_graph_add_distance(mg, n_tiles, -1, 0.3, 0);
            let n_edge = dm_mat_graph_add_edge_detect(mg, n_tiles, 1.5, 0.2, 0);
            let n_nrm = dm_mat_graph_add_height_to_normal(mg, n_dist, 2.0);
            assert_eq!(dm_mat_graph_set_outputs(mg, n_ffr as i32, -1, n_edge as i32, n_dist as i32, n_nrm as i32, -1, -1), 1);

            let ms = dm_mat_stack_create(32, 32);
            assert_eq!(dm_mat_stack_bake_mesh_maps(ms, scene, id, 4, 1), 1);
            let gl = dm_mat_stack_add_procedural_layer_from_graph(ms, mg);
            assert!(gl > 0);
            assert_eq!(dm_mat_stack_set_layer_projection(ms, gl, 1, 1.5, 4.0), 1);
            dm_mat_graph_destroy(mg);

            let fl = dm_mat_stack_add_fill_layer(ms, 0.4, 0.5, 0.6, 1.0, 0.8, 0.3, 0.5);
            assert!(fl > 0);
            assert_eq!(dm_mat_stack_set_channel_override(ms, fl, 2, 1, 3, 0.5), 1);
            assert_eq!(dm_mat_stack_add_mask_curvature(ms, fl, 0.5, 0.6, 0, 0.2, 4.0, 1, 0, 1.0), 1);
            let pl = dm_mat_stack_add_paint_layer(ms);
            assert!(dm_mat_stack_paint_3d_dab_ex(ms, scene, id, pl, 0.0, 0.0, 0.0, 0x1F, 1.0, 0.2, 0.1, 1.0, 0.0, 0.2, 0.7, 0.8, 1.0, 0, 0, 0, 0.0, 0.0, 1) > 0);
            assert!(dm_mat_stack_paint_3d_box_projection(ms, scene, id, pl, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.1, 0x1F, 1.0, 0.4, 0.0, 1.0, 0.1, 0.3, 0.6, 1.0) > 0);
            assert_eq!(dm_mat_stack_evaluate_dirty(ms), 1);
            assert_eq!(dm_mat_stack_undo(ms), 1);
            assert!(dm_mat_stack_polygon_fill_3d(ms, scene, id, pl, 0, 2, 0, 0x1F, 0.2, 0.8, 0.4, 1.0, 0.1, 0.4, 0.5, 1.0) > 0);
            // Verify Custom Channels + 16-bit UNORM / 16-bit Half-Float packing over C ABI!
            let cname = std::ffi::CString::new("subsurface").unwrap();
            assert_eq!(dm_mat_stack_set_color_format(ms, 4, 2, 1), 1);
            assert_eq!(dm_mat_stack_register_custom_channel(ms, cname.as_ptr(), 0.1, 0.2, 0.3, 1.0, 3, 2, 1), 1);
            assert!(dm_mat_stack_paint_custom_3d_dab(ms, scene, id, pl, cname.as_ptr(), 0.0, 0.0, 0.0, 3.0, -0.5, 5.0, 1.0, 0.8, 1.0, 0, 0) > 0);
            assert_eq!(dm_mat_stack_evaluate_dirty(ms), 1);
            let (mut mw, mut mh) = (0u32, 0u32);
            let ptr = dm_mat_stack_channel_ptr(ms, 0, &mut mw, &mut mh);
            assert!(!ptr.is_null() && mw == 32 && mh == 32);
            let cptr = dm_mat_stack_custom_channel_ptr(ms, cname.as_ptr(), &mut mw, &mut mh);
            assert!(!cptr.is_null() && mw == 32 && mh == 32);
            let mut u16_buf = vec![0u16; 32 * 32 * 4];
            assert_eq!(dm_mat_stack_pack_channel_u16(ms, 0, std::ptr::null(), 0, u16_buf.as_mut_ptr(), u16_buf.len() as u32), 32 * 32 * 4);
            assert_eq!(dm_mat_stack_pack_channel_f16(ms, 0, cname.as_ptr(), u16_buf.as_mut_ptr(), u16_buf.len() as u32), 32 * 32 * 4);
            dm_mat_stack_destroy(ms);

            // Verify First-Class Planar Split, Infinite-Line Intersect & Closest-Point-to-Line over C ABI!
            let sph = dm_mesh_create_icosphere(scene, 1.0, 2);
            let (mut pid, mut nid) = (0u64, 0u64);
            assert_eq!(dm_planar_split(scene, sph, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1, &mut pid, &mut nid), 1);
            assert!(pid != 0 && nid != 0);
            let mut line_hits = [DmLineHit::default(); 8];
            let nh = dm_mesh_infinite_line_intersect(scene, sph, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, line_hits.as_mut_ptr(), 8);
            assert_eq!(nh, 2);
            let cl = dm_mesh_closest_point_to_line(scene, sph, 2.5, 0.0, 0.0, 0.0, 1.0, 0.0);
            assert_eq!(cl.hit, 1);
            assert!((cl.distance - 1.5).abs() < 0.05);

            // Verify Selection & Traversal Engine (BoundaryRim, Mode Switch, Linked Flat, Similar, Chain) over C ABI!
            let rim_cnt = dm_select_by_trait(scene, id, 1, 0.0);
            assert_eq!(rim_cnt, 32 * 4, "32x32 grid must have 128 boundary rim edges!");
            let mut sel_buf = vec![0u32; 256];
            assert_eq!(dm_mesh_get_selected_indices(scene, id, 1, sel_buf.as_mut_ptr(), 256), 128);
            assert_eq!(dm_select_convert(scene, id, 1, 0, 1), 128);
            assert!(dm_select_linked_flat_faces(scene, sph, 0, 0.5, 0) >= 1);
            assert!(dm_select_similar(scene, sph, 2, 21, 0, 0.1) >= 1);

            // Verify glTF GLB + USD + FBX + GeoNodes + NLA + Cloth + RigidBody over C ABI!
            let mut glb_len = 0usize;
            let glb_ptr = dm_io_export_glb_scene(scene, sph, std::ptr::null(), &mut glb_len);
            assert!(!glb_ptr.is_null() && glb_len > 64);
            let reimp = dm_io_import_glb_scene(scene, glb_ptr, glb_len, std::ptr::null_mut());
            assert_ne!(reimp, DM_INVALID_MESH_ID);
            dm_bytes_free(glb_ptr, glb_len);

            let gg = dm_geo_graph_create();
            let g_sph = dm_geo_graph_add_icosphere(gg, 1.0, 2);
            let g_pts = dm_geo_graph_add_distribute_points(gg, g_sph, 20, 0.2, 7);
            let g_box = dm_geo_graph_add_cube(gg, 0.15);
            let g_inst = dm_geo_graph_add_instance_on_points(gg, g_pts, g_box, 1, 0.8, 1.2, 1, 9);
            dm_geo_graph_set_output(gg, g_inst);
            let proc_id = dm_geo_graph_evaluate_into_scene(gg, scene);
            assert_ne!(proc_id, DM_INVALID_MESH_ID);
            dm_geo_graph_destroy(gg);

            let nla = dm_nla_create();
            let tr = dm_nla_add_track(nla, std::ptr::null());
            let p_c = std::ffi::CString::new("smile").unwrap();
            let fs = [0.0f32, 10.0];
            let vs = [0.0f32, 1.0];
            assert_eq!(dm_nla_add_fcurve_strip(nla, tr, 0.0, 10.0, 0, 1.0, p_c.as_ptr(), fs.as_ptr(), vs.as_ptr(), 2), 1);
            let sv = dm_nla_evaluate_scalar(nla, 5.0, p_c.as_ptr());
            assert!((sv - 0.5).abs() < 0.05);
            dm_nla_destroy(nla);

            let cloth = dm_cloth_create(scene, sph, 1, 1.0, 1e-4, 1e-2);
            assert!(!cloth.is_null());
            assert_eq!(dm_cloth_step(cloth, scene, sph, 0.016, 4, 0, 0.0, 0.0, 0.0, 0.0, 1, -2.0), 1);
            dm_cloth_destroy(cloth);

            let rw = dm_rigid_world_create(-9.81, 1, 0.0);
            let rb = dm_rigid_world_add_sphere(rw, 0.0, 2.0, 0.0, 0.5, 1.0, 0.5, 0.4);
            assert_eq!(dm_rigid_world_step(rw, 0.1, 4), 1);
            let mut rpos = [0.0f32; 3];
            assert_eq!(dm_rigid_world_get_pose(rw, rb, rpos.as_mut_ptr(), std::ptr::null_mut()), 1);
            assert!(rpos[1] < 2.0);
            dm_rigid_world_destroy(rw);

            // Verify Frontend Viewport FFI: multi-object scene raycast, edit overlay, gizmo drag session & screen picking!
            let dup = dm_scene_duplicate_mesh(scene, sph);
            assert_ne!(dup, DM_INVALID_MESH_ID);
            assert!(dm_scene_mesh_count(scene) >= 4);
            let tx_far: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  25.0, 0.0, 0.0, 1.0];
            assert_eq!(dm_mesh_set_transform(scene, dup, tx_far.as_ptr()), 1);
            let s_hit = dm_scene_raycast(scene, 25.0, 0.0, 5.0, 0.0, 0.0, -1.0, 20.0);
            assert_eq!(s_hit.hit.hit, 1);
            assert_eq!(s_hit.mesh_id, dup);
            assert_eq!(dm_mesh_set_visible(scene, dup, 0), 1);
            let s_miss = dm_scene_raycast(scene, 25.0, 0.0, 5.0, 0.0, 0.0, -1.0, 20.0);
            assert_eq!(s_miss.hit.hit, 0);
            let id16: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0];
            assert!(dm_select_box_ndc(scene, sph, id16.as_ptr(), 0, -1.0, -1.0, 1.0, 1.0, 0, 1) > 0);
            let mut ov = std::mem::zeroed::<DmEditOverlayView>();
            assert_eq!(dm_mesh_sync_edit_overlay(scene, sph, &mut ov), 1);
            assert!(ov.edge_count > 0 && !ov.edge_pairs.is_null() && !ov.edge_flags.is_null());
            assert!(dm_edit_begin_transform(scene, sph) > 0);
            let dtx: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.25, 0.0, 1.0];
            assert!(dm_edit_update_transform(scene, sph, dtx.as_ptr()) > 0);
            assert_eq!(dm_edit_cancel_transform(scene, sph), 1);
            assert!(dm_edit_begin_transform(scene, sph) > 0);
            assert!(dm_edit_update_transform(scene, sph, dtx.as_ptr()) > 0);
            assert_eq!(dm_edit_end_transform(scene, sph), 1);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn ffi_frontend_gap_closure_suite() {
        unsafe {
            let scene = dm_scene_create();
            assert!(!scene.is_null());

            // 1. Thread-local error diagnostics on bad import
            let bad = b"not a valid glb";
            assert_eq!(dm_io_import_glb_scene(scene, bad.as_ptr(), bad.len(), std::ptr::null_mut()), DM_INVALID_MESH_ID);
            let elen = dm_last_error_len();
            assert!(elen > 5);
            let mut ebuf = vec![0u8; elen as usize + 1];
            let copied = dm_last_error_copy(ebuf.as_mut_ptr(), ebuf.len() as u32);
            let estr = std::str::from_utf8(&ebuf[..copied as usize]).unwrap();
            assert!(estr.contains("GLB"), "unexpected error: {estr}");

            // 2. Mesh metadata, bounds, audit stats, seam-split SurfaceRenderView & seam-clean UV overlay
            let cube = dm_mesh_create_cube(scene, 2.0);
            let cname = b"HeroCube";
            assert_eq!(dm_mesh_set_name(scene, cube, cname.as_ptr(), cname.len()), 1);
            let mut nbuf = [0u8; 64];
            let nlen = dm_mesh_get_name(scene, cube, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..nlen as usize], cname);

            let (mut bmin, mut bmax) = ([0.0f32; 3], [0.0f32; 3]);
            assert_eq!(dm_mesh_get_bounds(scene, cube, bmin.as_mut_ptr(), bmax.as_mut_ptr()), 1);
            assert!((bmin[0] + 1.0).abs() < 1e-4 && (bmax[0] - 1.0).abs() < 1e-4);

            let mut stats = DmMeshStats::default();
            assert_eq!(dm_mesh_audit_stats(scene, cube, &mut stats), 1);
            assert_eq!(stats.vertex_count, 8);
            assert_eq!(stats.tri_count, 12);
            assert_eq!(stats.is_watertight, 1);
            assert!((stats.surface_area - 24.0).abs() < 0.05);
            assert!((stats.signed_volume.abs() - 8.0).abs() < 0.05);

            // Add corner-domain UVs with distinct seam values + multi-material slots to test seam split!
            {
                let m = (*scene).inner.get_mut(cube).unwrap();
                m.ensure_topology();
                let hm = m.topo.as_ref().unwrap();
                let cc = hm.total_corner_slots();
                let mut cuvs = vec![[0.0f32; 2]; cc];
                for f in hm.face_alive.iter_ones() {
                    let start = hm.face_first_he[f as usize];
                    let mut he = start;
                    let mut k = 0;
                    loop {
                        cuvs[he as usize] = [f as f32 * 0.1 + (k % 2) as f32 * 0.05, (k / 2) as f32 * 0.05];
                        he = hm.he_next[he as usize];
                        k += 1;
                        if he == start || k > 8 { break; }
                    }
                }
                m.attrs.set_column(AttrDomain::Corner, dittomesh_core::semantic::UV0, dittomesh_core::AttrColumn::Vec2(cuvs));
                let fc = hm.total_face_slots();
                let mut mslots = vec![0u32; fc];
                if fc >= 2 { mslots[1] = 1; }
                m.attrs.set_column(AttrDomain::Face, dittomesh_core::semantic::MATERIAL_SLOT, dittomesh_core::AttrColumn::U32(mslots));
                m.material_names = vec!["BodyMat".into(), "TrimMat".into()];
                m.dirty.attribute_generation += 1;
            }

            let mut sv = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut sv), 1);
            assert!(sv.vertex_count > 8, "corner UV seams must split GPU vertices (got {})", sv.vertex_count);
            assert_eq!(sv.tri_count, 12);
            assert_eq!(sv.material_count, 2);
            assert!(!sv.tri_material_slots.is_null());
            let slots_sl = slice::from_raw_parts(sv.tri_material_slots, sv.tri_count as usize);
            assert!(slots_sl.contains(&0) && slots_sl.contains(&1));

            assert_eq!(dm_mesh_material_count(scene, cube), 2);
            let mlen = dm_mesh_material_name(scene, cube, 1, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..mlen as usize], b"TrimMat");

            let mut uv_ov = std::mem::zeroed::<DmUvOverlayView>();
            assert_eq!(dm_mesh_sync_uv_overlay(scene, cube, &mut uv_ov), 1);
            assert_eq!(uv_ov.edge_count, 24, "6 quads x 4 half-edges = 24 UV edges");
            assert!(!uv_ov.uv_edge_pairs.is_null());

            // 3. Element picking + manual edge tags + Undo/Redo label chain
            let id16: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  0.0, 0.0, 0.0, 1.0];
            let pv = dm_mesh_pick_vertex_ndc(scene, cube, id16.as_ptr(), 1.0, 1.0, 0.5);
            assert_ne!(pv, DM_NO_HIT);
            let pe = dm_mesh_pick_edge_ndc(scene, cube, id16.as_ptr(), 1.0, 0.0, 0.5);
            assert_ne!(pe, DM_NO_HIT);
            assert_eq!(dm_edit_set_edge_seam(scene, cube, pe, 1), 1);
            assert_eq!(dm_edit_set_edge_sharp(scene, cube, pe, 1), 1);
            assert_eq!(dm_edit_set_edge_crease(scene, cube, pe, 0.75), 1);
            assert_eq!(dm_mesh_undo_count(scene, cube), 3);
            let ulen = dm_mesh_undo_label(scene, cube, 2, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..ulen as usize], b"Set Edge Crease");
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(dm_mesh_redo_count(scene, cube), 1);
            let rlen = dm_mesh_redo_label(scene, cube, 0, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..rlen as usize], b"Set Edge Crease");
            assert_eq!(dm_mesh_redo(scene, cube), 1);

            // 4. Modifier Stack FFI (add, inspect, reorder, toggle, apply_all + undo!)
            let m0 = dm_modifier_add_subsurf(scene, cube, 1);
            let m1 = dm_modifier_add_smooth(scene, cube, 0.3, 1);
            assert_eq!(m0, 0);
            assert_eq!(m1, 1);
            assert_eq!(dm_modifier_count(scene, cube), 2);
            let (mut mk, mut me) = (0u32, 0u32);
            let mnl = dm_modifier_get_info(scene, cube, 0, &mut mk, &mut me, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(mk, 0);
            assert_eq!(me, 1);
            assert_eq!(&nbuf[..mnl as usize], b"Subdivision");
            assert_eq!(dm_modifier_move(scene, cube, 1, 0), 1);
            assert_eq!(dm_modifier_set_enabled(scene, cube, 0, 0), 1);
            let applied = dm_modifier_apply_all(scene, cube);
            assert!(applied.vert_count > 8);
            assert_eq!(dm_modifier_count(scene, cube), 0);
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(dm_mesh_audit_stats(scene, cube, &mut stats), 1);
            assert_eq!(stats.vertex_count, 8, "undoing Apply Modifiers must restore 8-vert cube");

            // 5. Skeleton introspection + world bones + NLA apply_to_skeleton
            let skel = dm_skeleton_create();
            let b0 = dm_skeleton_add_bone(skel, -1, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
            let b1 = dm_skeleton_add_bone(skel, b0 as i32, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0);
            let bn = b"SpineUpper";
            assert_eq!(dm_skeleton_set_bone_name(skel, b1 as u32, bn.as_ptr(), bn.len()), 1);
            assert_eq!(dm_skeleton_bone_count(skel), 2);
            let bnl = dm_skeleton_get_bone_name(skel, b1 as u32, nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..bnl as usize], bn);
            let mut binfo = DmBoneInfo::default();
            assert_eq!(dm_skeleton_get_bone_info(skel, b1 as u32, &mut binfo), 1);
            assert_eq!(binfo.parent, 0);
            let (mut heads, mut tails) = ([0.0f32; 6], [0.0f32; 6]);
            assert_eq!(dm_skeleton_eval_world_bones(skel, heads.as_mut_ptr(), tails.as_mut_ptr(), 2), 2);
            assert!((tails[4] - 2.0).abs() < 1e-3);

            let nla = dm_nla_create();
            let tr = dm_nla_add_track(nla, std::ptr::null());
            let fs = [0.0f32, 10.0];
            let locs = [0.0f32, 0.0, 0.0, 1.0, 0.0, 0.0];
            assert_eq!(
                dm_nla_add_bone_strip(
                    nla, tr, 0.0, 10.0, 0, 1.0, b1,
                    fs.as_ptr(), locs.as_ptr(), std::ptr::null(), std::ptr::null(), 2
                ),
                1
            );
            assert!(dm_nla_apply_to_skeleton(nla, skel, 5.0) >= 1);
            assert_eq!(dm_skeleton_get_bone_info(skel, b1 as u32, &mut binfo), 1);
            assert!((binfo.pose_location[0] - 0.5).abs() < 0.05);
            dm_nla_destroy(nla);

            // 6. MaterialStack frontend bridge + native PNG decode
            let ms = dm_mat_stack_create(32, 32);
            let fl = dm_mat_stack_add_fill_layer(ms, 0.2, 0.4, 0.8, 1.0, 0.0, 0.5, 0.5);
            let pl = dm_mat_stack_add_paint_layer(ms);
            assert_eq!(dm_mat_stack_layer_count(ms), 2);
            let (mut lid, mut lkind, mut lvis, mut lop, mut lbl, mut lch) = (0, 0, 0, 0.0, 0, 0);
            assert!(dm_mat_stack_layer_info(ms, 1, &mut lid, &mut lkind, &mut lvis, &mut lop, &mut lbl, &mut lch, nbuf.as_mut_ptr(), nbuf.len() as u32) > 0);
            assert_eq!(lid, pl);
            assert_eq!(lkind, 1);
            assert!(dm_mat_stack_paint_2d_dab(ms, pl, 0.5, 0.5, 0xFF, 1.0, 0.1, 0.1, 1.0, 0.0, 0.2, 0.8, 0.25, 1.0, 0, 1) > 0);
            let mut drect = [0u32; 4];
            assert_eq!(dm_mat_stack_dirty_rect(ms, drect.as_mut_ptr()), 1);
            assert!(drect[2] > drect[0] && drect[3] > drect[1]);
            assert_eq!(dm_mat_stack_evaluate_dirty(ms), 1);
            let mut rgba8 = vec![0u8; 32 * 32 * 4];
            assert_eq!(dm_mat_stack_pack_channel_rgba8(ms, 0, 1, rgba8.as_mut_ptr(), rgba8.len() as u32), 32 * 32 * 4);
            // Export PNG -> decode via native PNG FFI -> load back into paint layer!
            let mut png_len = 0usize;
            let png_ptr = dm_mat_stack_export_png(ms, 0, 0, 1, &mut png_len);
            assert!(!png_ptr.is_null() && png_len > 32);
            let (mut pw, mut ph, mut pblen, mut pflen) = (0u32, 0u32, 0usize, 0usize);
            let dec8 = dm_image_decode_png_rgba8(png_ptr, png_len, &mut pw, &mut ph, &mut pblen);
            assert!(!dec8.is_null() && pw == 32 && ph == 32 && pblen == 32 * 32 * 4);
            dm_bytes_free(dec8, pblen);
            let decf = dm_image_decode_png_rgba32f(png_ptr, png_len, 1, &mut pw, &mut ph, &mut pflen);
            assert!(!decf.is_null() && pflen == 32 * 32 * 4);
            dm_floats_free(decf, pflen);
            assert_eq!(dm_mat_stack_load_png_into_paint_layer(ms, pl, 0, png_ptr, png_len, 1), 1);
            dm_bytes_free(png_ptr, png_len);
            assert_eq!(dm_mat_stack_move_layer(ms, 1, 0), 1);
            assert_eq!(dm_mat_stack_remove_layer(ms, fl), 1);
            assert_eq!(dm_mat_stack_layer_count(ms), 1);
            dm_mat_stack_destroy(ms);

            // 7. Multi-object `.d3d` scene archive roundtrip!
            let sph = dm_mesh_create_icosphere(scene, 1.0, 1);
            let sname = b"CompanionSphere";
            assert_eq!(dm_mesh_set_name(scene, sph, sname.as_ptr(), sname.len()), 1);
            let tx: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  5.0, 2.0, -3.0, 1.0];
            assert_eq!(dm_mesh_set_transform(scene, sph, tx.as_ptr()), 1);
            assert_eq!(dm_mesh_set_visible(scene, sph, 0), 1);

            let mut d3d_len = 0usize;
            let d3d_ptr = dm_scene_export_d3d(scene, skel, &mut d3d_len);
            assert!(!d3d_ptr.is_null() && d3d_len > 64);

            let scene2 = dm_scene_create();
            let mut loaded_ids = [0u64; 8];
            let mut skel2: *mut DmSkeleton = std::ptr::null_mut();
            let loaded_n = dm_scene_import_d3d(scene2, d3d_ptr, d3d_len, loaded_ids.as_mut_ptr(), 8, &mut skel2);
            dm_bytes_free(d3d_ptr, d3d_len);
            assert_eq!(loaded_n, 2);
            assert!(!skel2.is_null());
            assert_eq!(dm_skeleton_bone_count(skel2), 2);
            let nlen0 = dm_mesh_get_name(scene2, loaded_ids[0], nbuf.as_mut_ptr(), nbuf.len() as u32);
            assert_eq!(&nbuf[..nlen0 as usize], cname);
            assert_eq!(dm_mesh_material_count(scene2, loaded_ids[0]), 2);
            let mut tx2 = [0.0f32; 16];
            assert_eq!(dm_mesh_get_transform(scene2, loaded_ids[1], tx2.as_mut_ptr()), 1);
            assert!((tx2[12] - 5.0).abs() < 1e-4 && (tx2[13] - 2.0).abs() < 1e-4 && (tx2[14] + 3.0).abs() < 1e-4);

            dm_skeleton_destroy(skel);
            dm_skeleton_destroy(skel2);
            dm_scene_destroy(scene2);

            // 8. Regression: raycast -> Sculpt mode (Morton reorder) -> transformed sculpt stroke -> raycast + SurfaceRenderView sync!
            let tsph = dm_mesh_create_icosphere(scene, 1.0, 3);
            let moved: [f32; 16] = [1.0, 0.0, 0.0, 0.0,  0.0, 1.0, 0.0, 0.0,  0.0, 0.0, 1.0, 0.0,  40.0, 0.0, 0.0, 1.0];
            assert_eq!(dm_mesh_set_transform(scene, tsph, moved.as_ptr()), 1);
            let h0 = dm_scene_raycast(scene, 40.0, 0.0, 5.0, 0.0, 0.0, -1.0, 20.0);
            assert_eq!(h0.hit.hit, 1);
            assert_eq!(h0.mesh_id, tsph);
            let mut srv_before = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, tsph, &mut srv_before), 1);
            let z_max_before = srv_before.bounds_max[2];

            assert_eq!(dm_mesh_set_mode(scene, tsph, 2), 1); // Morton reorder on >64 verts
            assert_eq!(dm_sculpt_begin_stroke(scene, tsph, 0, h0.hit.pos_x, h0.hit.pos_y, h0.hit.pos_z), 1);
            let bp = DmBrushParams { kind: 0, falloff: 0, radius: 0.45, strength: 0.35, ..Default::default() };
            let dr = dm_sculpt_dab(scene, tsph, h0.hit.pos_x, h0.hit.pos_y, h0.hit.pos_z, h0.hit.norm_x, h0.hit.norm_y, h0.hit.norm_z, &bp);
            assert!(dr.modified_vertices > 10, "transformed mesh sculpt must modify vertices (got {})", dr.modified_vertices);
            let sr = dm_sculpt_stroke_to(scene, tsph, h0.hit.pos_x + 0.3, h0.hit.pos_y + 0.2, h0.hit.pos_z, h0.hit.norm_x, h0.hit.norm_y, h0.hit.norm_z, &bp, 0.15);
            assert!(sr.modified_vertices > 10);
            assert_eq!(dm_sculpt_end_stroke(scene, tsph), 1);

            let mut srv_after = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, tsph, &mut srv_after), 1);
            assert!(srv_after.bounds_max[2] > z_max_before + 0.03, "SurfaceRenderView must reflect sculpted bulge (before={}, after={})!", z_max_before, srv_after.bounds_max[2]);
            // Verify raycast hits the NEW sculpted bulge (closer t)!
            let h1 = dm_scene_raycast(scene, 40.0, 0.0, 5.0, 0.0, 0.0, -1.0, 20.0);
            assert_eq!(h1.hit.hit, 1);
            assert!(h1.hit.t < h0.hit.t - 0.02, "raycast after sculpt must hit closer sculpted surface!");

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn ffi_dyntopo_cube_sculpt_undo_and_simple_subdiv() {
        unsafe {
            let audit_of = |scene: *const DmScene, mesh_id: u64| -> DmMeshStats {
                let mut s = DmMeshStats::default();
                assert_eq!(dm_mesh_audit_stats(scene, mesh_id, &mut s), 1);
                s
            };
            let scene = dm_scene_create();
            let cube = dm_mesh_create_cube(scene, 2.0);
            assert_eq!(audit_of(scene, cube).vertex_count, 8);

            // 1. Simple (linear) subdivide MUST preserve exact cube bounds, volume, and sharp planar shape!
            let s1 = dm_edit_subdivide_simple(scene, cube, 1);
            assert_eq!(s1.vert_count, 26);
            assert_eq!(s1.face_count, 24);
            let mut srv_sub = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut srv_sub), 1);
            for a in 0..3 {
                assert!((srv_sub.bounds_min[a] + 1.0).abs() < 1e-5, "subdivide_simple changed min bound!");
                assert!((srv_sub.bounds_max[a] - 1.0).abs() < 1e-5, "subdivide_simple changed max bound!");
            }
            // Every vertex of a subdivided [-1,1]^3 cube must lie on the boundary max(|x|,|y|,|z|) == 1.0!
            let m_ref = (*scene).inner.get(cube).unwrap();
            for i in 0..m_ref.geom.vertex_count() {
                let mx = m_ref.geom.px[i].abs().max(m_ref.geom.py[i].abs()).max(m_ref.geom.pz[i].abs());
                assert!((mx - 1.0).abs() < 1e-5, "subdivide_simple moved vertex off cube surface: max={}", mx);
            }
            let audit_sub = audit_of(scene, cube);
            assert_eq!(audit_sub.boundary_edges, 0);
            assert_eq!(audit_sub.non_manifold_edges, 0);
            assert_eq!(audit_sub.is_watertight, 1);
            assert!((audit_sub.signed_volume - 8.0).abs() < 1e-3, "cube volume must stay 8.0, got {}", audit_sub.signed_volume);
            assert!((audit_sub.surface_area - 24.0).abs() < 1e-3, "cube area must stay 24.0, got {}", audit_sub.surface_area);

            // Undo simple subdivide back to the raw 8-vertex cube!
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(audit_of(scene, cube).vertex_count, 8);

            // 2. Reproduce Ditto3dInteractionController's EXACT dyntopo sculpt sequence on the raw 8-vert Cube:
            //    setMode(Sculpt) -> dyntopo_refine (before beginStroke!) -> beginStroke -> dab -> 8x (dyntopo_refine + strokeTo) -> endStroke
            assert_eq!(dm_mesh_set_mode(scene, cube, 2), 1);
            let brushes = [
                (0u32, 0.55f32, 0.50f32, -0.45f32, 0.45f32, 0.25f32), // Draw across +Z face
                (1u32, 0.50f32, 0.55f32, -0.40f32, 0.40f32, -0.25f32), // Clay across +Z face
                (2u32, 0.45f32, 0.45f32, 0.0f32, 0.0f32, 0.0f32),      // Smooth center
            ];
            for (stroke_i, &(kind, radius, strength, x0, x1, y_off)) in brushes.iter().enumerate() {
                let detail = (radius * 0.16).clamp(0.03, 0.14);
                let h_start = dm_scene_raycast(scene, x0, y_off, 5.0, 0.0, 0.0, -1.0, 20.0);
                assert_eq!(h_start.hit.hit, 1, "raycast start hit failed on stroke {}", stroke_i);

                // Match frontend order: refine right BEFORE beginStroke, then beginStroke, then dab!
                dm_mesh_dyntopo_refine(scene, cube, h_start.hit.pos_x, h_start.hit.pos_y, h_start.hit.pos_z, radius, detail);
                assert_eq!(dm_sculpt_begin_stroke(scene, cube, kind, h_start.hit.pos_x, h_start.hit.pos_y, h_start.hit.pos_z), 1);
                let bp = DmBrushParams { kind, falloff: 0, radius, strength, ..Default::default() };
                dm_sculpt_dab(scene, cube, h_start.hit.pos_x, h_start.hit.pos_y, h_start.hit.pos_z, h_start.hit.norm_x, h_start.hit.norm_y, h_start.hit.norm_z, &bp);

                for step in 1..=8 {
                    let t = step as f32 / 8.0;
                    let sx = x0 + (x1 - x0) * t;
                    let sy = y_off + 0.12 * (t * std::f32::consts::PI).sin();
                    let h = dm_scene_raycast(scene, sx, sy, 5.0, 0.0, 0.0, -1.0, 20.0);
                    assert_eq!(h.hit.hit, 1, "raycast failed at stroke {} step {}", stroke_i, step);
                    dm_mesh_dyntopo_refine(scene, cube, h.hit.pos_x, h.hit.pos_y, h.hit.pos_z, radius, detail);
                    dm_sculpt_stroke_to(scene, cube, h.hit.pos_x, h.hit.pos_y, h.hit.pos_z, h.hit.norm_x, h.hit.norm_y, h.hit.norm_z, &bp, 0.15);
                }
                assert_eq!(dm_sculpt_end_stroke(scene, cube), 1);

                // Every single stroke must leave a 100% watertight, manifold, non-spikey mesh!
                let audit = audit_of(scene, cube);
                assert_eq!(audit.boundary_edges, 0, "stroke {} created boundary holes!", stroke_i);
                assert_eq!(audit.non_manifold_edges, 0, "stroke {} created non-manifold edges!", stroke_i);
                assert_eq!(audit.degenerate_tris, 0, "stroke {} created degenerate triangles!", stroke_i);
                assert_eq!(audit.is_watertight, 1, "stroke {} broke watertightness!", stroke_i);
            }

            // Verify displacement is smooth & bounded (no spikes shooting > 0.6 units off the [-1,1] cube!)
            let m_sculpt = (*scene).inner.get(cube).unwrap();
            assert!(m_sculpt.geom.vertex_count() > 80, "dyntopo must have refined the cube!");
            let mut max_z = f32::NEG_INFINITY;
            let mut inverted_tris = 0u32;
            for t in 0..m_sculpt.geom.tri_count() {
                let a = m_sculpt.geom.tri_indices[t * 3] as usize;
                let b = m_sculpt.geom.tri_indices[t * 3 + 1] as usize;
                let c = m_sculpt.geom.tri_indices[t * 3 + 2] as usize;
                let p0 = [m_sculpt.geom.px[a], m_sculpt.geom.py[a], m_sculpt.geom.pz[a]];
                let p1 = [m_sculpt.geom.px[b], m_sculpt.geom.py[b], m_sculpt.geom.pz[b]];
                let p2 = [m_sculpt.geom.px[c], m_sculpt.geom.py[c], m_sculpt.geom.pz[c]];
                max_z = max_z.max(p0[2]).max(p1[2]).max(p2[2]);
                let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
                let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
                let fn_ = [
                    e1[1] * e2[2] - e1[2] * e2[1],
                    e1[2] * e2[0] - e1[0] * e2[2],
                    e1[0] * e2[1] - e1[1] * e2[0],
                ];
                let vn = [
                    m_sculpt.geom.nx[a] + m_sculpt.geom.nx[b] + m_sculpt.geom.nx[c],
                    m_sculpt.geom.ny[a] + m_sculpt.geom.ny[b] + m_sculpt.geom.ny[c],
                    m_sculpt.geom.nz[a] + m_sculpt.geom.nz[b] + m_sculpt.geom.nz[c],
                ];
                if fn_[0] * vn[0] + fn_[1] * vn[1] + fn_[2] * vn[2] < 0.0 {
                    inverted_tris += 1;
                }
            }
            assert!(max_z > 1.04 && max_z < 1.65, "sculpted displacement must be smooth & bounded (max_z={})", max_z);
            assert_eq!(inverted_tris, 0, "dyntopo sculpt must have ZERO inverted triangles!");

            // 3. Pressing Ctrl+Z 3 times MUST cleanly undo all 3 strokes (1 undo step per stroke!) back to the exact 8-vert Cube!
            assert_eq!(dm_mesh_undo_count(scene, cube), 3, "expected exactly 1 undo step per dyntopo stroke");
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(audit_of(scene, cube).is_watertight, 1);
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(audit_of(scene, cube).is_watertight, 1);
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!(audit_of(scene, cube).vertex_count, 8, "3rd undo must restore exact 8-vertex cube!");
            let audit_restored = audit_of(scene, cube);
            assert_eq!(audit_restored.is_watertight, 1);
            assert!((audit_restored.signed_volume - 8.0).abs() < 1e-3, "restored cube volume must be 8.0, got {}", audit_restored.signed_volume);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn ffi_selection_dissolve_tri_to_face_and_material_paint_suite() {
        unsafe {
            let scene = dm_scene_create();
            let ico = dm_mesh_create_icosphere(scene, 1.0, 2);
            assert!(ico > 0);
            assert_eq!(dm_mesh_set_mode(scene, ico, 1), 1);

            // 1. Fresh single-click selection on vert/edge/face must resize bitsets & bump attribute_generation.
            let gen0 = (*scene).inner.get(ico).unwrap().dirty.attribute_generation;
            assert_eq!(dm_edit_set_selected(scene, ico, 0, 5, 1), 1);
            assert_eq!(dm_edit_set_selected(scene, ico, 1, 7, 1), 1);
            assert_eq!(dm_edit_set_selected(scene, ico, 2, 0, 1), 1);
            assert_eq!(dm_edit_set_selected(scene, ico, 2, 1, 1), 1);
            let gen1 = (*scene).inner.get(ico).unwrap().dirty.attribute_generation;
            assert!(gen1 > gen0, "dm_edit_set_selected must bump attribute_generation");

            // 2. Dissolve adjacent faces into an n-gon & verify tri_to_face maps every triangle cleanly.
            let m = (*scene).inner.get(ico).unwrap();
            let topo = m.topo.as_ref().unwrap();
            let mut adj_pair = None;
            for e in topo.edge_alive.iter_ones() {
                if topo.edge_radial_count(e) == 2 {
                    let (f0, f1) = topo.edge_incident_faces(e);
                    if f0 != u32::MAX && f1 != u32::MAX && f0 != f1 {
                        adj_pair = Some((f0, f1));
                        break;
                    }
                }
            }
            let (f0, f1) = adj_pair.expect("icosphere has adjacent faces");
            dm_edit_clear_selection(scene, ico, 2);
            dm_edit_set_selected(scene, ico, 2, f0, 1);
            dm_edit_set_selected(scene, ico, 2, f1, 1);
            let res = dm_edit_dissolve_selected_faces(scene, ico);
            assert!(res.face_count < res.tri_count, "dissolved quad must have fewer faces than triangles");
            let mut t2f_count = 0u32;
            let t2f_ptr = dm_mesh_tri_to_face(scene, ico, &mut t2f_count);
            assert!(!t2f_ptr.is_null());
            assert_eq!(t2f_count, res.tri_count);
            let t2f = std::slice::from_raw_parts(t2f_ptr, t2f_count as usize);
            assert!(t2f.iter().all(|&f| f < res.face_count), "all tri_to_face entries must be valid face IDs");

            // 3. Material stack fill values, fill PBR maps, and 3D PBR material dab with radial/origin symmetry.
            let _ = dm_uv_smart_project(scene, ico, 66.0, 0.02);
            let stack = dm_mat_stack_create(64, 64);
            let fill_id = dm_mat_stack_add_fill_layer(stack, 0.5, 0.5, 0.5, 1.0, 0.8, 0.3, 0.0);
            assert!(fill_id > 0);
            assert_eq!(dm_mat_stack_set_fill_values(stack, fill_id, 0.9, 0.2, 0.1, 1.0, 0.9, 0.2, 0.5, 0.0, 0.0, 0.0), 1);

            let tex_base = vec![0xFF2288EEu32 as i32; 16 * 16];
            let tex_aorm = vec![0xFF0040E0u32 as i32; 16 * 16];
            let tex_em = vec![0xFF000000u32 as i32; 16 * 16];
            assert_eq!(
                dm_mat_stack_set_fill_pbr_maps(stack, fill_id, 16, 16, tex_base.as_ptr(), tex_aorm.as_ptr(), tex_em.as_ptr()),
                1
            );
            let paint_id = dm_mat_stack_add_paint_layer(stack);
            let painted = dm_mat_stack_paint_3d_material_dab(
                stack, scene, ico, paint_id,
                0.0, 0.0, 1.0,
                0x1F,
                0.1, 0.9, 0.2, 1.0, 0.2, 0.4, 0.5,
                0.5, 1.0, 0,
                1, 0.0, 0.0, 0.0,
                2, 1,
                0, 2.0,
                16, 16,
                tex_base.as_ptr(), tex_aorm.as_ptr(), tex_em.as_ptr(),
            );
            assert!(painted > 0, "3D material dab on UV-unwrapped icosphere must paint pixels");
            assert_eq!(dm_mat_stack_evaluate_dirty(stack), 1);

            // 4. Verify 3D paint lands at the EXACT SurfaceRenderView UV of the clicked front vertex,
            // NOT at the opposite/back vertex, and UV select/transform/undo work end-to-end.
            let sph = dm_mesh_create_icosphere(scene, 1.0, 3);
            let islands = dm_uv_smart_project(scene, sph, 0.95, 0.02);
            assert!(islands >= 2, "icosphere smart project should produce non-overlapping islands, got {islands}");
            let mut sv = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, sph, &mut sv), 1);
            let verts = std::slice::from_raw_parts(sv.moonshine_vertices, sv.vertex_count as usize);
            let front_v = verts.iter().max_by(|a, b| a.pz.partial_cmp(&b.pz).unwrap()).unwrap();
            let back_v = verts.iter().min_by(|a, b| a.pz.partial_cmp(&b.pz).unwrap()).unwrap();

            let pstack = dm_mat_stack_create(128, 128);
            let _f = dm_mat_stack_add_fill_layer(pstack, 0.5, 0.5, 0.5, 1.0, 0.0, 0.5, 0.0);
            let pl = dm_mat_stack_add_paint_layer(pstack);
            let mut base_argb = vec![0u32; 128 * 128];
            let mut aorm_argb = vec![0u32; 128 * 128];
            let mut dirty_rect = [0u32; 4];
            assert_eq!(
                dm_mat_stack_pack_dirty_base_aorm(
                    pstack,
                    base_argb.as_mut_ptr(),
                    aorm_argb.as_mut_ptr(),
                    (128 * 128) as u32,
                    1,
                    dirty_rect.as_mut_ptr(),
                ),
                1
            );
            assert_eq!(dirty_rect, [0, 0, 128, 128]);

            assert_eq!(dm_mat_stack_begin_paint_stroke(pstack, pl), 1);
            let hits = dm_mat_stack_paint_3d_material_dab(
                pstack, scene, sph, pl,
                front_v.px, front_v.py, front_v.pz,
                0x01,
                1.0, 0.05, 0.05, 1.0, 0.0, 0.5, 0.5,
                0.28, 1.0, 0,
                0, 0.0, 0.0, 0.0,
                1, 1,
                0, 1.0,
                0, 0,
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
            );
            assert!(hits > 0, "dab at front vertex must hit pixels");
            assert_eq!(dm_mat_stack_end_paint_stroke(pstack), 1);
            let mut dab_rect = [0u32; 4];
            assert_eq!(
                dm_mat_stack_pack_dirty_base_aorm(
                    pstack,
                    base_argb.as_mut_ptr(),
                    aorm_argb.as_mut_ptr(),
                    (128 * 128) as u32,
                    0,
                    dab_rect.as_mut_ptr(),
                ),
                1
            );
            assert!(
                dab_rect[2] > 0 && dab_rect[3] > 0 && (dab_rect[2] < 128 || dab_rect[3] < 128),
                "incremental dirty pack must only touch local dab sub-rect, got {dab_rect:?}"
            );
            let sample_argb = |u: f32, v: f32, buf: &[u32]| -> [u8; 3] {
                let x = ((u.rem_euclid(1.0) * 128.0) as usize).min(127);
                let y = (((1.0 - v.rem_euclid(1.0)) * 128.0) as usize).min(127);
                let px = buf[y * 128 + x];
                [((px >> 16) & 0xFF) as u8, ((px >> 8) & 0xFF) as u8, (px & 0xFF) as u8]
            };
            let front_rgb = sample_argb(front_v.uv0_u, front_v.uv0_v, &base_argb);
            let back_rgb = sample_argb(back_v.uv0_u, back_v.uv0_v, &base_argb);
            assert!(front_rgb[0] > 200 && front_rgb[1] < 120, "front vertex must be painted red, got {front_rgb:?}");
            assert!((back_rgb[0] as i32 - back_rgb[2] as i32).abs() < 15, "back vertex must stay neutral grey, got {back_rgb:?}");

            // Verify pixel-exact Paint Stroke Undo & Redo!
            assert_eq!(dm_mat_stack_undo(pstack), 1, "paint stroke undo must succeed");
            assert_eq!(
                dm_mat_stack_pack_dirty_base_aorm(
                    pstack,
                    base_argb.as_mut_ptr(),
                    aorm_argb.as_mut_ptr(),
                    (128 * 128) as u32,
                    0,
                    dab_rect.as_mut_ptr(),
                ),
                1
            );
            let undone_rgb = sample_argb(front_v.uv0_u, front_v.uv0_v, &base_argb);
            assert!(
                (undone_rgb[0] as i32 - undone_rgb[2] as i32).abs() < 15,
                "undone front vertex must revert to neutral grey, got {undone_rgb:?}"
            );
            assert_eq!(dm_mat_stack_redo(pstack), 1, "paint stroke redo must succeed");
            assert_eq!(
                dm_mat_stack_pack_dirty_base_aorm(
                    pstack,
                    base_argb.as_mut_ptr(),
                    aorm_argb.as_mut_ptr(),
                    (128 * 128) as u32,
                    0,
                    dab_rect.as_mut_ptr(),
                ),
                1
            );
            let redone_rgb = sample_argb(front_v.uv0_u, front_v.uv0_v, &base_argb);
            assert!(
                redone_rgb[0] > 200 && redone_rgb[1] < 120,
                "redone front vertex must restore red paint, got {redone_rgb:?}"
            );

            // Verify 3D triplanar material painting produces real Height->Normal bumps AND zero white seam freeze!
            let mut pat_base = vec![0i32; 32 * 32];
            let mut pat_aorm = vec![0i32; 32 * 32];
            for py in 0..32 {
                for px in 0..32 {
                    let stripe = if (px / 4) % 2 == 0 { 1 } else { 0 };
                    let bc = if stripe != 0 { 0xFF8C5A34u32 } else { 0xFF3A2212u32 };
                    let ht = if stripe != 0 { 230u32 } else { 30u32 };
                    pat_base[py * 32 + px] = bc as i32;
                    pat_aorm[py * 32 + px] = ((ht << 24) | (255u32 << 16) | (150u32 << 8)) as i32;
                }
            }
            let pat_hits = dm_mat_stack_paint_3d_material_dab(
                pstack, scene, sph, pl,
                front_v.px, front_v.py, front_v.pz,
                0x1F,
                1.0, 1.0, 1.0, 1.0, 0.0, 0.5, 0.5,
                0.45, 1.0, 0,
                0, 0.0, 0.0, 0.0,
                1, 1,
                0, 2.0,
                32, 32,
                pat_base.as_ptr(), pat_aorm.as_ptr(), std::ptr::null(),
            );
            assert!(pat_hits > 0, "material pattern dab must hit pixels");
            let mut normal_argb = vec![0u32; 128 * 128];
            let mut em_argb = vec![0u32; 128 * 128];
            assert_eq!(
                dm_mat_stack_pack_dirty_pbr(
                    pstack,
                    base_argb.as_mut_ptr(),
                    aorm_argb.as_mut_ptr(),
                    normal_argb.as_mut_ptr(),
                    em_argb.as_mut_ptr(),
                    (128 * 128) as u32,
                    1,
                    dab_rect.as_mut_ptr(),
                ),
                1
            );
            let bumped_px = normal_argb.iter().filter(|&&px| {
                let nx = ((px >> 16) & 0xFF) as i32;
                let ny = ((px >> 8) & 0xFF) as i32;
                (nx - 128).abs() > 10 || (ny - 128).abs() > 10
            }).count();
            assert!(bumped_px > 20, "painting material height map must synthesize non-flat tangent normals, got {bumped_px}");

            // 5. Verify UV island select + transform + orient + undo round-trip.
            let sel_tris = dm_uv_select_island_at(scene, sph, front_v.uv0_u, front_v.uv0_v, 0);
            assert!(sel_tris > 0, "clicking UV island must select triangles");
            let moved = dm_uv_transform_selected(scene, sph, 0.05, 0.0, 0.0, 1.0, 1.0, 1);
            assert!(moved > 0, "transforming selected UV island must move corners");
            let _ = dm_uv_orient_selected(scene, sph);
            assert_eq!(dm_mesh_undo(scene, sph), 1, "UV orient must be undoable");
            assert_eq!(dm_mesh_undo(scene, sph), 1, "UV transform must be undoable");

            // 6. Verify dissolving a multi-face patch produces a clean, raycast-selectable n-gon
            // without stale selection or inverted fan triangles.
            let dsph = dm_mesh_create_icosphere(scene, 1.0, 2);
            let hit_before = dm_mesh_raycast(scene, dsph, 0.0, 0.0, 5.0, 0.0, 0.0, -1.0, 100.0);
            assert_eq!(hit_before.hit, 1);
            let mut t2f_count = 0u32;
            let t2f_ptr = dm_mesh_tri_to_face(scene, dsph, &mut t2f_count);
            assert!(!t2f_ptr.is_null() && hit_before.tri_index < t2f_count);
            let seed_face = *t2f_ptr.add(hit_before.tri_index as usize);
            let faces_before = t2f_count;
            assert_eq!(dm_edit_set_selected(scene, dsph, 2, seed_face, 1), 1);
            assert!(dm_select_more(scene, dsph, 2, 1) > 1, "select_more should grow face patch");
            let dissolved = dm_edit_dissolve_selected_faces(scene, dsph);
            assert!(dissolved.face_count > 0 && dissolved.face_count < faces_before, "dissolving contiguous face patch must reduce face count, got {}", dissolved.face_count);
            let hit_after = dm_mesh_raycast(scene, dsph, 0.0, 0.0, 5.0, 0.0, 0.0, -1.0, 100.0);
            assert_eq!(hit_after.hit, 1, "dissolved n-gon must still be raycastable");
            assert!(hit_after.norm_z > 0.5, "dissolved n-gon normal must face outward (+Z), got nz={}", hit_after.norm_z);

            dm_mat_stack_destroy(pstack);
            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn round3_pbvh_raycast_fast_path_sculpt_mask_visual_and_zero_hashmap_paint_undo() {
        unsafe {
            let scene = dm_scene_create();
            // 1. Subdiv-5 icosphere = 20,480 tris: sculpt 20 dabs + 20 raycasts must stay on PBVH without rebuilding RayBvh.
            let sph = dm_mesh_create_icosphere(scene, 1.0, 5);
            dm_mesh_set_mode(scene, sph, 2); // Sculpt
            let t0 = std::time::Instant::now();
            dm_sculpt_begin_stroke(scene, sph, 0, 0.0, 0.0, 1.0);
            for i in 0..20 {
                let x = -0.3 + i as f32 * 0.03;
                let hit = dm_mesh_raycast(scene, sph, x, 0.0, 4.0, 0.0, 0.0, -1.0, 50.0);
                assert_eq!(hit.hit, 1, "PBVH raycast must hit sculpted sphere at step {i}");
                let params = DmBrushParams {
                    kind: 0, // Draw
                    falloff: 0,
                    radius: 0.25,
                    strength: 0.35,
                    secondary: 0.5,
                    invert: 0,
                    symmetry: 0,
                    radial_x: 1,
                    radial_y: 1,
                    radial_z: 1,
                };
                let _ = dm_sculpt_dab(scene, sph, hit.pos_x, hit.pos_y, hit.pos_z, hit.norm_x, hit.norm_y, hit.norm_z, &params);
            }
            dm_sculpt_end_stroke(scene, sph);
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            // Verify RayBvh was NOT rebuilt during the sculpt stroke!
            assert!(!(*scene).inner.get(sph).unwrap().ray_bvh.is_valid(), "sculpt raycasts must use live PBVH instead of rebuilding RayBvh");
            assert!(elapsed_ms < 500.0, "20 sculpt dabs + 20 raycasts on 20k-tri sphere took {elapsed_ms:.2} ms");

            // 2. Sculpt Mask must visibly darken packed vertex colors (`unorm8_color`).
            let mask_params = DmBrushParams {
                kind: 11, // Mask
                falloff: 0,
                radius: 0.6,
                strength: 1.0,
                secondary: 1.0,
                invert: 0,
                symmetry: 0,
                radial_x: 1,
                radial_y: 1,
                radial_z: 1,
            };
            dm_sculpt_begin_stroke(scene, sph, 11, 0.0, 0.0, 1.0);
            let mr = dm_sculpt_dab(scene, sph, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, &mask_params);
            dm_sculpt_end_stroke(scene, sph);
            assert!(mr.modified_vertices > 0, "Mask brush must modify vertices");
            let mut sview: DmSurfaceRenderView = std::mem::zeroed();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, sph, &mut sview), 1);
            let verts = std::slice::from_raw_parts(sview.moonshine_vertices, sview.vertex_count as usize);
            let darkened = verts.iter().filter(|v| (v.unorm8_color & 0xFF) < 120).count();
            assert!(darkened > 0, "Sculpt mask must visibly darken vertex colors in MoonshineVertex48, got 0 darkened");
            assert!(dm_mesh_mask_sharpen(scene, sph, 0.5) > 0);
            assert!(dm_mesh_cloth_filter(scene, sph, 1, 0.1, 1) > 0);

            // 3. Round 3 Material Layer Filter + Triplanar Noise Mask + Zero-HashMap Paint Stroke Undo!
            let cube = dm_mesh_create_cube(scene, 2.0);
            assert!(dm_uv_smart_project(scene, cube, 1.0, 0.02) > 0);
            assert_eq!(dm_select_all(scene, cube, 2, 1), 6);
            assert!(dm_uv_mirror_selected(scene, cube, 0) > 0);

            let stack = dm_mat_stack_create(128, 128);
            let fill_id = dm_mat_stack_add_fill_layer(stack, 0.5, 0.5, 0.5, 1.0, 0.0, 0.5, 0.0);
            assert_eq!(dm_mat_stack_add_mask_noise(stack, fill_id, 4.0, 0.5, 0.5, 7), 1);
            assert_eq!(dm_mat_stack_add_layer_filter(stack, fill_id, 1, 0.1, 0.2, 0.0), 1);
            assert_eq!(dm_mat_stack_clear_layer_filters(stack, fill_id), 1);

            let paint_id = dm_mat_stack_add_paint_layer(stack);
            assert_eq!(dm_mat_stack_begin_paint_stroke(stack, paint_id), 1);
            let painted = dm_mat_stack_paint_3d_material_dab(
                stack, scene, cube, paint_id,
                0.0, 0.0, 1.0,
                0x1F,
                1.0, 0.1, 0.1, 1.0,
                0.0, 0.4, 0.5,
                0.8, 1.0, 0, 0,
                0.0, 0.0, 0.0, 1, 1, 0,
                1.0, 0, 0,
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
            );
            assert!(painted > 0);
            assert_eq!(dm_mat_stack_end_paint_stroke(stack), 1);
            assert_eq!(dm_mat_stack_undo(stack), 1, "Zero-HashMap paint stroke must undo cleanly");

            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn round3_dyntopo_uv_preserve_simultaneous_symmetry_tight_pack_and_zero_normal_frame() {
        unsafe {
            let scene = dm_scene_create();

            // 1. Dyntopo UV preservation: smart-project -> dyntopo refine -> ZERO (0,0) corners & UVs preserved!
            let sph = dm_mesh_create_icosphere(scene, 1.0, 2);
            let islands = dm_uv_smart_project(scene, sph, 0.95, 0.02);
            assert!(islands >= 2);
            let tris_before = (*scene).inner.get(sph).unwrap().geom.tri_count();
            let ops = dm_mesh_dyntopo_refine(scene, sph, 0.0, 0.0, 1.0, 0.65, 0.08);
            assert!(ops > 0, "dyntopo must split edges on subdiv-2 icosphere");
            let m_after = (*scene).inner.get(sph).unwrap();
            assert!(m_after.geom.tri_count() > tris_before);
            let cuv = m_after
                .attrs
                .get_vec2(dittomesh_core::AttrDomain::Corner, dittomesh_core::attr::semantic::UV0)
                .expect("Corner UV0 must remain present after Dyntopo");
            assert_eq!(cuv.len(), m_after.geom.tri_count() * 3);
            let zero_corners = cuv.iter().filter(|u| u[0] == 0.0 && u[1] == 0.0).count();
            assert_eq!(zero_corners, 0, "Dyntopo must never leave (0,0) fallback UV corners");

            // 2. Tight Skyline UV packing fills UV space without giant top/right gaps!
            let packed = dm_uv_pack_udim(scene, sph, 1, 0.02);
            assert!(packed >= 1);
            let cuv_packed = (*scene).inner.get(sph).unwrap()
                .attrs
                .get_vec2(dittomesh_core::AttrDomain::Corner, dittomesh_core::attr::semantic::UV0)
                .unwrap();
            let (mut min_u, mut max_u, mut min_v, mut max_v) = (1.0f32, 0.0f32, 1.0f32, 0.0f32);
            for u in cuv_packed {
                min_u = min_u.min(u[0]); max_u = max_u.max(u[0]);
                min_v = min_v.min(u[1]); max_v = max_v.max(u[1]);
            }
            let span_u = max_u - min_u;
            let span_v = max_v - min_v;
            assert!(
                span_u > 0.78 && span_v > 0.78,
                "Tight skyline packing must fill both axes (got span_u={span_u:.3}, span_v={span_v:.3})"
            );

            // 3. True Simultaneous Sculpt Symmetry (Smooth + Draw across X=0 mirror plane)!
            let sym_mesh = dm_mesh_create_sculpt_grid(scene, 2.0, 2.0, 16, 16);
            assert_eq!(dm_mesh_set_mode(scene, sym_mesh, 2), 1);
            let draw_sym = DmBrushParams {
                kind: 0, // Draw
                falloff: 0,
                radius: 0.65,
                strength: 0.6,
                secondary: 0.5,
                invert: 0,
                symmetry: 1, // X mirror
                radial_x: 1, radial_y: 1, radial_z: 1,
            };
            dm_sculpt_begin_stroke(scene, sym_mesh, 0, 0.2, 0.0, 0.0);
            dm_sculpt_dab(scene, sym_mesh, 0.2, 0.0, 0.0, 0.0, 1.0, 0.0, &draw_sym);
            dm_sculpt_end_stroke(scene, sym_mesh);
            let smooth_sym = DmBrushParams { kind: 4, ..draw_sym }; // Smooth
            dm_sculpt_begin_stroke(scene, sym_mesh, 4, 0.15, 0.0, 0.0);
            for _ in 0..4 {
                dm_sculpt_dab(scene, sym_mesh, 0.15, 0.0, 0.0, 0.0, 1.0, 0.0, &smooth_sym);
            }
            dm_sculpt_end_stroke(scene, sym_mesh);
            let gm = &(*scene).inner.get(sym_mesh).unwrap().geom;
            // Every vertex on the X=0 mirror plane must remain on X=0 (zero asymmetric drift!).
            let mut center_verts = 0usize;
            for i in 0..gm.vertex_count() {
                if gm.px[i].abs() < 0.05 && gm.pz[i].abs() < 0.9 {
                    assert!(
                        gm.px[i].abs() < 1e-4,
                        "Mirror-plane vertex drifted asymmetrically to x={}", gm.px[i]
                    );
                    center_verts += 1;
                }
            }
            assert!(center_verts > 0, "expected vertices on X=0 mirror plane");

            // 4. Zero 6px normal-map rectangular frame artifact & zero-drift BrushAligned + alignment modes!
            let pstack = dm_mat_stack_create(128, 128);
            let _f = dm_mat_stack_add_fill_layer(pstack, 0.7, 0.7, 0.7, 1.0, 0.0, 0.5, 0.5);
            let pl = dm_mat_stack_add_paint_layer(pstack);
            let mut pat_base = vec![0i32; 16 * 16];
            let mut pat_aorm = vec![0i32; 16 * 16];
            for py in 0..16 {
                for px in 0..16 {
                    let bright = if (px / 4 + py / 4) % 2 == 0 { 1 } else { 0 };
                    pat_base[py * 16 + px] = (if bright != 0 { 0xFFEEEEEEu32 } else { 0xFF222222u32 }) as i32;
                    let ht = if bright != 0 { 220u32 } else { 40u32 };
                    pat_aorm[py * 16 + px] = ((ht << 24) | (255u32 << 16) | (128u32 << 8)) as i32;
                }
            }
            // Test all 4 alignment modes (`BrushAligned`, `ModelAligned`, `WorldAligned`, `Uv`).
            for mode in 0u32..=3u32 {
                assert_eq!(dm_mat_stack_set_brush_alignment(pstack, mode), 1);
                assert_eq!(dm_mat_stack_begin_paint_stroke(pstack, pl), 1);
                let hits = dm_mat_stack_paint_3d_material_dab(
                    pstack, scene, sph, pl,
                    0.0, 0.0, 1.0,
                    0x1F,
                    0.05, 0.05, 0.05, 1.0, 0.0, 0.5, 0.5,
                    0.25, 0.9, 0, 0,
                    0.0, 0.0, 0.0, 1, 1, 0,
                    2.0, 16, 16,
                    pat_base.as_ptr(), pat_aorm.as_ptr(), std::ptr::null(),
                );
                assert!(hits > 0, "alignment mode {mode} must paint texels");
                assert_eq!(dm_mat_stack_evaluate_dirty(pstack), 1);
                assert_eq!(dm_mat_stack_end_paint_stroke(pstack), 1);
            }

            // Repeated uniform-height black-dot dabs must produce ZERO normal perturbations anywhere!
            let clean_stack = dm_mat_stack_create(128, 128);
            let _cf = dm_mat_stack_add_fill_layer(clean_stack, 0.72, 0.72, 0.75, 1.0, 0.0, 0.48, 0.5);
            let cpl = dm_mat_stack_add_paint_layer(clean_stack);
            assert_eq!(dm_mat_stack_evaluate_dirty(clean_stack), 1);
            for _ in 0..8 {
                let _ = dm_mat_stack_paint_3d_material_dab(
                    clean_stack, scene, sph, cpl,
                    0.0, 0.0, 1.0,
                    0x1F,
                    0.05, 0.05, 0.05, 1.0, 0.0, 0.48, 0.5,
                    0.22, 0.9, 0, 0,
                    0.0, 0.0, 0.0, 1, 1, 0,
                    1.0, 0, 0,
                    std::ptr::null(), std::ptr::null(), std::ptr::null(),
                );
                assert_eq!(dm_mat_stack_evaluate_dirty(clean_stack), 1);
            }
            let mut nrm_buf = vec![0u32; 128 * 128];
            let mut bc_buf = vec![0u32; 128 * 128];
            let mut aorm_buf = vec![0u32; 128 * 128];
            let mut em_buf = vec![0u32; 128 * 128];
            let mut drect = [0u32; 4];
            assert_eq!(
                dm_mat_stack_pack_dirty_pbr(
                    clean_stack,
                    bc_buf.as_mut_ptr(),
                    aorm_buf.as_mut_ptr(),
                    nrm_buf.as_mut_ptr(),
                    em_buf.as_mut_ptr(),
                    (128 * 128) as u32,
                    1,
                    drect.as_mut_ptr(),
                ),
                1
            );
            let rogue_normals = nrm_buf.iter().filter(|&&px| {
                let nx = ((px >> 16) & 0xFF) as i32;
                let ny = ((px >> 8) & 0xFF) as i32;
                (nx - 128).abs() > 2 || (ny - 128).abs() > 2
            }).count();
            assert_eq!(rogue_normals, 0, "Uniform-height repeated dabs must produce ZERO normal-map artifacts");

            dm_mat_stack_destroy(clean_stack);
            dm_mat_stack_destroy(pstack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn face_groups_udim_seamless_blending_displacement_and_exact_select_through() {
        unsafe {
            let scene = dm_scene_create();
            let sph = dm_mesh_create_icosphere(scene, 1.0, 2);
            assert_eq!(dm_uv_smart_project(scene, sph, 0.95, 0.02), 2);
            // Pack into 2 UDIM tiles (1001 & 1002) and verify detection!
            assert!(dm_uv_pack_udim(scene, sph, 2, 0.02) >= 2);
            let (mut cols, mut rows) = (0u32, 0u32);
            assert_eq!(dm_mesh_detect_udim_grid(scene, sph, &mut cols, &mut rows), 1);
            assert_eq!(cols, 2, "UDIM pack into 2 tiles must detect 2 columns");
            assert_eq!(rows, 1);

            // Exact 100%-coverage Select-Through (X-Ray) on Box, Circle, and Lasso!
            let id16: [f32; 16] = [
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            ];
            let total_faces = (*scene).inner.get(sph).unwrap().geom.tri_count() as u32;
            let box_all = dm_select_box_ndc(scene, sph, id16.as_ptr(), 2, -1.5, -1.5, 1.5, 1.5, 0, 1);
            assert_eq!(box_all, total_faces, "X-Ray box select must include 100% of faces (including occluded back faces)");
            let box_front = dm_select_box_ndc(scene, sph, id16.as_ptr(), 2, -1.5, -1.5, 1.5, 1.5, 0, 0);
            assert!(box_front < total_faces && box_front > 0, "Non-X-Ray must occlude back faces");
            let circ_all = dm_select_circle_ndc(scene, sph, id16.as_ptr(), 2, 0.0, 0.0, 2.0, 1.0, 0, 1);
            assert_eq!(circ_all, total_faces, "X-Ray brush/circle select must include 100% of faces");
            let lasso = [-1.5f32, -1.5, 1.5, -1.5, 1.5, 1.5, -1.5, 1.5];
            let lasso_all = dm_select_lasso_ndc(scene, sph, id16.as_ptr(), 2, lasso.as_ptr(), 4, 0, 1);
            assert_eq!(lasso_all, total_faces, "X-Ray lasso select must include 100% of faces");

            // Face Groups: select top half -> assign new Face Group -> list & select back!
            let top_sel = dm_select_box_ndc(scene, sph, id16.as_ptr(), 2, -1.5, 0.05, 1.5, 1.5, 0, 1);
            assert!(top_sel > 0 && top_sel < total_faces);
            let mut new_gid = 0i32;
            let assigned = dm_mesh_assign_face_group_from_selection(scene, sph, 0, &mut new_gid);
            assert_eq!(assigned, top_sel);
            assert!(new_gid >= 1);
            let mut gids = [0i32; 8];
            let mut gcnts = [0u32; 8];
            let n_groups = dm_mesh_list_face_groups(scene, sph, gids.as_mut_ptr(), gcnts.as_mut_ptr(), 8);
            assert_eq!(n_groups, 2, "Mesh must now have default group 0 and new top group");
            assert_eq!(dm_mesh_select_face_group(scene, sph, new_gid, 0), assigned);

            // Multi-Tile UDIM Material Stack + Seamless UV Tiling + Face Group Mask & Isolation + Crack-Free Displacement!
            let ustack = dm_mat_stack_create_udim(128, 128, cols, rows);
            assert_eq!(dm_mat_stack_bake_mesh_maps(ustack, scene, sph, 8, 4), 1);
            let _f0 = dm_mat_stack_add_fill_layer(ustack, 0.6, 0.6, 0.6, 1.0, 0.0, 0.5, 0.5);
            let f1 = dm_mat_stack_add_fill_layer(ustack, 0.9, 0.2, 0.1, 1.0, 0.2, 0.3, 0.85);
            assert_eq!(dm_mat_stack_add_mask_face_group(ustack, f1, new_gid, 2.0), 1);
            assert_eq!(dm_mat_stack_set_layer_uv_transform(ustack, f1, 1, 3.0, 0.1, 0.2, 0.5, 4.0, 0.2), 1);
            assert_eq!(dm_mat_stack_set_seam_blend(ustack, 3), 1);

            let pl = dm_mat_stack_add_paint_layer(ustack);
            // Isolate painting strictly to `new_gid`, then polygon-fill by FaceGroup!
            assert_eq!(dm_mat_stack_set_active_face_group(ustack, 1, new_gid), 1);
            let filled = dm_mat_stack_polygon_fill_3d(
                ustack, scene, sph, pl, 0, 4, 0, 0x1F,
                0.1, 0.8, 0.2, 1.0, 0.0, 0.4, 0.7, 1.0,
            );
            assert!(filled > 0, "PolygonFill FaceGroup must fill texels");
            assert_eq!(dm_mat_stack_evaluate_dirty(ustack), 1);

            // Verify both UDIM tiles (1001 & 1002) export valid non-empty PNGs!
            let sz0 = dm_mat_stack_export_udim_tile_png(ustack, 0, 0, 0, std::ptr::null_mut(), 0);
            let sz1 = dm_mat_stack_export_udim_tile_png(ustack, 0, 1, 0, std::ptr::null_mut(), 0);
            assert!(sz0 > 64 && sz1 > 64, "Both UDIM tiles 1001 & 1002 must export PNGs (got {sz0}, {sz1})");

            // Crack-free height displacement across UDIMs & UV seams!
            let moved = dm_mat_stack_displace_mesh(ustack, scene, sph, 0.12, 0.5);
            assert!(moved > 0, "Crack-free height displacement must displace mesh vertices");

            // 2D Texture Map UDIM painting + Non-Destructive Projected 3D Stroke Recording & Re-Projection!
            assert!(
                dm_mat_stack_paint_2d_udim(
                    ustack, pl, 1.5, 0.5, 0x1F,
                    0.2, 0.4, 0.9, 0.0, 0.4, 0.6,
                    0.08, 0.9, 0, 0, 0, 1.0,
                ) > 0,
                "2D UDIM paint dab on tile 1002 must paint pixels"
            );
            assert_eq!(dm_mat_stack_begin_paint_stroke(ustack, pl), 1);
            assert!(
                dm_mat_stack_paint_3d_material_dab(
                    ustack, scene, sph, pl,
                    0.0, 0.0, 1.0, 0x1F,
                    0.95, 0.1, 0.1, 1.0, 0.0, 0.35, 0.6,
                    0.35, 0.9, 0, 0,
                    0.0, 0.0, 0.0, 1, 1, 0,
                    1.0, 0, 0,
                    std::ptr::null(), std::ptr::null(), std::ptr::null(),
                ) > 0
            );
            assert_eq!(dm_mat_stack_end_paint_stroke(ustack), 1);
            assert_eq!(dm_mat_stack_stroke_count(ustack), 1, "Projected 3D stroke must be recorded");
            // Re-project recorded 3D strokes onto higher resolution (256x256 per UDIM tile)!
            let replayed = dm_mat_stack_reproject_strokes(ustack, scene, sph, 256, 256, cols, rows);
            assert!(replayed >= 1, "Re-projection must replay recorded 3D brush strokes onto new resolution/UDIMs");

            dm_mat_stack_destroy(ustack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn consecutive_sculpt_dabs_stay_localized_for_partial_vbo_upload() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            assert!(dm_edit_subdivide_catmull_clark(scene, id, 6).vert_count > 0);
            assert_eq!(dm_mesh_set_mode(scene, id, 2), 1); // MeshMode::Sculpt
            let mut view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, id, &mut view), 1);
            assert!(view.vertex_count >= 24_000, "Expected >= 24k verts, got {}", view.vertex_count);
            let mut buf = [DirtyRange::default(); 32];
            // Initial rebuild consumes full VBO upload (-1).
            let init_cnt = dm_mesh_surface_consume_dirty_ranges(scene, id, buf.as_mut_ptr(), 32);
            assert_eq!(init_cnt, -1);

            let bp = DmBrushParams {
                kind: 0,
                radius: 0.22,
                strength: 0.35,
                falloff: 0,
                invert: 0,
                secondary: 0.0,
                symmetry: 0,
                radial_x: 1,
                radial_y: 1,
                radial_z: 1,
            };
            assert_eq!(dm_sculpt_begin_stroke(scene, id, 0, 0.0, 0.0, 1.0), 1);
            for step in 0..20usize {
                let angle = (step as f32) * 0.06;
                let px = angle.sin();
                let pz = angle.cos();
                dm_sculpt_stroke_to(scene, id, px, 0.0, pz, px, 0.0, pz, &bp, 0.15);
                assert_eq!(dm_mesh_sync_surface_render_view(scene, id, &mut view), 1);
                let cnt = dm_mesh_surface_consume_dirty_ranges(scene, id, buf.as_mut_ptr(), 32);
                assert!(cnt > 0, "Dab {step} fell back to full VBO upload (cnt={cnt}) instead of localized dirty ranges!");
                let dab_dirty: u32 = buf[..cnt as usize].iter().map(|r| r.count).sum();
                assert!(dab_dirty > 0, "Dab {step} should report touched vertices");
                assert!(
                    dab_dirty < view.vertex_count / 4,
                    "Dab {step} dirty vertices ({dab_dirty}) must stay below {}",
                    view.vertex_count / 4
                );
            }
            dm_sculpt_end_stroke(scene, id);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn live_modifier_stack_evaluates_non_destructively_in_render_view() {
        unsafe {
            let scene = dm_scene_create();
            let cube = dm_mesh_create_cube(scene, 2.0);
            let mut base_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut base_view), 1);
            assert_eq!(base_view.tri_count, 12);

            // 1. Add Subdivision (level 1) via universal dm_modifier_set_slot: live view updates, base mesh stays 8 verts / 12 tris!
            let s0 = dm_modifier_set_slot(scene, cube, u32::MAX, 0, 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            assert_eq!(s0, 0);
            let mut sub_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut sub_view), 1);
            assert!(sub_view.tri_count > 12, "live Subsurf must multiply rendered triangles: {}", sub_view.tri_count);
            assert_ne!(sub_view.geometry_generation, base_view.geometry_generation);
            assert_eq!((*scene).inner.get(cube).unwrap().geom.vertex_count(), 8, "base cube must stay untouched");

            // 2. Add Array (count=3, offset_x=2.5): live view triples tris & expands bounds_max[0].
            let s1 = dm_modifier_set_slot(scene, cube, u32::MAX, 4, 1, 3.0, 2.5, 0.0, 0.0, 0.0, 1.0, 360.0, 0.0);
            assert_eq!(s1, 1);
            let mut arr_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut arr_view), 1);
            assert_eq!(arr_view.tri_count, sub_view.tri_count * 3);
            assert!(arr_view.bounds_max[0] > base_view.bounds_max[0] + 4.0);

            // 3. Edit slot 1 in-place (count=2): updates live view while reusing slot 0 cache.
            assert_eq!(dm_modifier_set_slot(scene, cube, 1, 4, 1, 2.0, 2.5, 0.0, 0.0, 0.0, 1.0, 360.0, 0.0), 1);
            let mut arr2_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut arr2_view), 1);
            assert_eq!(arr2_view.tri_count, sub_view.tri_count * 2);

            // 4. Toggle both modifiers off: live view snaps back cleanly to base cube (12 tris).
            assert_eq!(dm_modifier_set_enabled(scene, cube, 0, 0), 1);
            assert_eq!(dm_modifier_set_enabled(scene, cube, 1, 0), 1);
            let mut off_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut off_view), 1);
            assert_eq!(off_view.tri_count, 12);
            assert_ne!(off_view.geometry_generation, arr2_view.geometry_generation);

            // 5. Re-enable and Apply ONLY slot 0 (Subsurf): base mesh commits Subsurf, slot 1 (Array) remains live!
            assert_eq!(dm_modifier_set_enabled(scene, cube, 0, 1), 1);
            assert_eq!(dm_modifier_set_enabled(scene, cube, 1, 1), 1);
            let applied = dm_modifier_apply_at(scene, cube, 0);
            assert!(applied.tri_count > 12);
            assert_eq!(dm_modifier_count(scene, cube), 1);
            let mut post_apply_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut post_apply_view), 1);
            assert_eq!(post_apply_view.tri_count, applied.tri_count * 2);

            // 6. Undo Apply restores 8-vertex base cube cleanly, and Clear removes all modifiers.
            assert_eq!(dm_mesh_undo(scene, cube), 1);
            assert_eq!((*scene).inner.get(cube).unwrap().geom.vertex_count(), 8);
            assert_eq!(dm_modifier_clear(scene, cube), 1);
            assert_eq!(dm_modifier_count(scene, cube), 0);
            let mut final_view = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, cube, &mut final_view), 1);
            assert_eq!(final_view.tri_count, 12);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn geo_graph_eval_bytecode_supports_live_inplace_update_and_combiners() {
        unsafe {
            let scene = dm_scene_create();
            // Build: [0] Icosphere(1.2, 2) -> [1] SetPositionNoise(0, scale=2.5, amp=0.25) -> [2] DualMesh(1)
            let kinds = [1u32, 21u32, 27u32];
            let in0s = [u32::MAX, 0u32, 1u32];
            let in1s = [u32::MAX, u32::MAX, u32::MAX];
            let mut params = [0.0f32; 3 * GEO_BYTECODE_PARAM_STRIDE];
            params[0] = 1.2;
            params[1] = 2.0;
            params[GEO_BYTECODE_PARAM_STRIDE] = 2.5;
            params[GEO_BYTECODE_PARAM_STRIDE + 1] = 0.25;
            params[GEO_BYTECODE_PARAM_STRIDE + 2] = 3.0;
            params[GEO_BYTECODE_PARAM_STRIDE + 3] = 1.0;
            params[GEO_BYTECODE_PARAM_STRIDE + 4] = 1.0;

            let id = dm_geo_graph_eval_bytecode(
                scene,
                DM_INVALID_MESH_ID,
                3,
                kinds.as_ptr(),
                in0s.as_ptr(),
                in1s.as_ptr(),
                params.as_ptr(),
                2,
            );
            assert_ne!(id, DM_INVALID_MESH_ID);
            let mut v1 = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, id, &mut v1), 1);
            assert!(v1.tri_count > 100);

            // Live in-place update: switch output to [0] Icosphere with subdiv 3 on the SAME mesh_id!
            params[1] = 3.0;
            let same_id = dm_geo_graph_eval_bytecode(
                scene,
                id,
                3,
                kinds.as_ptr(),
                in0s.as_ptr(),
                in1s.as_ptr(),
                params.as_ptr(),
                0,
            );
            assert_eq!(same_id, id, "live evaluation must update target mesh in-place without spawning duplicates");
            let mut v2 = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, id, &mut v2), 1);
            assert_ne!(v2.tri_count, v1.tri_count);
            assert_ne!(v2.geometry_generation, v1.geometry_generation);

            // Boolean Difference combiner: Cube(2.0) - Icosphere(1.25, 2)
            let bkinds = [0u32, 1u32, 41u32];
            let bin0s = [u32::MAX, u32::MAX, 0u32];
            let bin1s = [u32::MAX, u32::MAX, 1u32];
            let mut bparams = [0.0f32; 3 * GEO_BYTECODE_PARAM_STRIDE];
            bparams[0] = 2.0;
            bparams[GEO_BYTECODE_PARAM_STRIDE] = 1.25;
            bparams[GEO_BYTECODE_PARAM_STRIDE + 1] = 2.0;
            bparams[2 * GEO_BYTECODE_PARAM_STRIDE] = 1.0; // Difference
            let bid = dm_geo_graph_eval_bytecode(
                scene,
                id,
                3,
                bkinds.as_ptr(),
                bin0s.as_ptr(),
                bin1s.as_ptr(),
                bparams.as_ptr(),
                2,
            );
            assert_eq!(bid, id);
            let mut v3 = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, id, &mut v3), 1);
            assert!(v3.tri_count > 20);

            // SceneObject input node (kind 29): clone existing scene cube -> DualMesh (Cube -> Octahedron)
            let src_cube = dm_mesh_create_cube(scene, 2.0);
            let skinds = [29u32, 27u32];
            let sin0s = [u32::MAX, 0u32];
            let sin1s = [u32::MAX, u32::MAX];
            let mut sparams = [0.0f32; 2 * GEO_BYTECODE_PARAM_STRIDE];
            sparams[0] = (src_cube & 0xFFFF) as f32;
            sparams[1] = ((src_cube >> 16) & 0xFFFF) as f32;
            sparams[2] = ((src_cube >> 32) & 0xFFFF) as f32;
            let dual_id = dm_geo_graph_eval_bytecode(
                scene,
                DM_INVALID_MESH_ID,
                2,
                skinds.as_ptr(),
                sin0s.as_ptr(),
                sin1s.as_ptr(),
                sparams.as_ptr(),
                1,
            );
            assert_ne!(dual_id, DM_INVALID_MESH_ID);
            let mut v4 = std::mem::zeroed::<DmSurfaceRenderView>();
            assert_eq!(dm_mesh_sync_surface_render_view(scene, dual_id, &mut v4), 1);
            assert!(v4.tri_count >= 8);

            dm_scene_destroy(scene);
        }
    }
}

// Paint archives are independent of mesh handles. On restore the current mesh supplies the UV gutter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_serialize(stack: *const DmMaterialStack, out_len: *mut usize) -> *mut u8 {
    catch_ffi_panic("dm_mat_stack_serialize", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    if out_len.is_null() { return std::ptr::null_mut(); }
    unsafe { *out_len = 0 };
    let Some(stack) = (unsafe { stack.as_ref() }) else {
        set_last_error("Missing material stack");
        return std::ptr::null_mut();
    };
    into_boxed_c_bytes(stack.inner.to_archive(), out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_deserialize(
    scene: *const DmScene, mesh_id: u64, bytes: *const u8, len: usize,
) -> *mut DmMaterialStack {
    catch_ffi_panic("dm_mat_stack_deserialize", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    let Some(mesh) = (unsafe { scene.as_ref() }).and_then(|s| s.inner.get(mesh_id)) else {
        set_last_error("Missing paint mesh");
        return std::ptr::null_mut();
    };
    if bytes.is_null() || len > isize::MAX as usize {
        set_last_error("Missing paint archive");
        return std::ptr::null_mut();
    }
    let data = unsafe { slice::from_raw_parts(bytes, len) };
    match dittomesh_core::MaterialLayerStack::from_archive(data) {
        Ok(mut inner) => {
            inner.sync_uv_gutter(mesh);
            Box::into_raw(Box::new(DmMaterialStack::holding(inner)))
        }
        Err(msg) => {
            set_last_error(msg);
            std::ptr::null_mut()
        }
    }
})
}

#[cfg(test)]
mod paint_archive_tests {
    use super::*;

    #[test]
    fn paint_archive_ffi_roundtrip_rebinds_to_mesh_and_replays_strokes() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            dm_uv_smart_project(scene, id, 0.95, 0.02);
            let stack = dm_mat_stack_create(32, 32);
            let layer = dm_mat_stack_add_paint_layer(stack);
            assert_eq!(dm_mat_stack_sync_uv_gutter(stack, scene, id), 1);
            assert_eq!(dm_mat_stack_begin_paint_stroke(stack, layer), 1);
            let points = [0.0, 0.0, 1.0, 0.2, 0.0, 1.0];
            let hits = dm_mat_stack_paint_3d_material_ribbon(
                stack, scene, id, layer, points.as_ptr(), 2, 31, 0.8, 0.2, 0.4, 1.0,
                0.1, 0.3, 0.5, 0.75, 1.0, 0, 0, 0., 0., 0., 1, 1, 0, 1.0, 0, 0,
                std::ptr::null(), std::ptr::null(), std::ptr::null(),
            );
            assert!(hits > 0);
            assert_eq!(dm_mat_stack_end_paint_stroke(stack), 1);
            dm_mat_stack_evaluate_dirty(stack);
            let mut size = 0;
            let bytes = dm_mat_stack_serialize(stack, &mut size);
            assert!(!bytes.is_null() && size > 24);
            let other = dm_mesh_create_cube(scene, 2.0);
            dm_uv_smart_project(scene, other, 0.95, 0.02);
            assert!(dm_mat_stack_deserialize(scene, other, bytes, size - 1).is_null());
            let restored = dm_mat_stack_deserialize(scene, other, bytes, size);
            dm_bytes_free(bytes, size);
            assert!(!restored.is_null());
            dm_mat_stack_evaluate_dirty(restored);
            assert_eq!((*stack).inner.composite.base_color.data, (*restored).inner.composite.base_color.data);
            assert_eq!(dm_mat_stack_stroke_count(restored), 1);
            assert!(dm_mat_stack_reproject_strokes(restored, scene, other, 64, 64, 1, 1) > 0);
            dm_mat_stack_destroy(stack);
            dm_mat_stack_destroy(restored);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn a_material_goes_out_as_a_document_and_its_pictures() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            let stack = dm_mat_stack_create(16, 16);
            let fill = dm_mat_stack_add_fill_layer(stack, 0.5, 0.4, 0.3, 1.0, 0.0, 0.5, 0.5);
            assert_eq!(dm_mat_stack_glow_strength(stack), 1.0);
            assert_eq!(dm_mat_stack_set_fill_values(stack, fill, 0.5, 0.4, 0.3, 1.0, 0.0, 0.5, 0.5, 4.0, 1.0, 0.0), 1);
            assert_eq!(dm_mat_stack_register_custom_channel(stack, c"Wetness".as_ptr(), 0.0, 0.0, 0.0, 1.0, 1, 4, 0), 1);
            dm_mat_stack_set_fill_custom_channel(stack, fill, c"Wetness".as_ptr(), 0.5, 0.5, 0.5, 1.0);
            dm_mat_stack_evaluate_dirty(stack);
            assert_eq!(dm_mat_stack_glow_strength(stack), 4.0);
            let file = |index| {
                let mut size = 0;
                let bytes = dm_io_export_material_file(scene, id, [stack].as_ptr(), 1, c"Cube".as_ptr(), c"maps".as_ptr(), index, &mut size);
                (!bytes.is_null()).then(|| {
                    let all = std::slice::from_raw_parts(bytes, size).to_vec();
                    dm_bytes_free(bytes, size);
                    let path = 4 + u32::from_le_bytes(all[..4].try_into().unwrap()) as usize;
                    (String::from_utf8(all[4..path].to_vec()).unwrap(), all[path..].to_vec())
                })
            };
            let files: Vec<_> = (0..).map_while(file).collect();
            assert_eq!(files[0].0, "Cube.mtlx");
            let document = String::from_utf8(files[0].1.clone()).unwrap();
            assert!(files.len() > 5 && files[1..].iter().all(|(path, bytes)| document.contains(path.as_str()) && bytes.starts_with(b"\x89PNG")));
            assert!(files.iter().any(|(path, _)| path.ends_with("_Wetness.png")), "{document}");
            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn a_stack_for_one_material_reaches_only_its_faces() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            dm_uv_smart_project(scene, id, 0.95, 0.02);
            let down = |stack: *mut DmMaterialStack| dm_mat_stack_raycast(stack, scene, id, 0.1, 5.0, 0.2, 0.0, -1.0, 0.0, 100.0);
            let top = dm_mesh_raycast(scene, id, 0.1, 5.0, 0.2, 0.0, -1.0, 0.0, 100.0);
            // The top of the cube has the second material.
            let mesh = (*scene).inner.get_mut(id).unwrap();
            let faces = mesh.geom.tri_to_face.iter().max().unwrap() + 1;
            let slots = (0..faces).map(|f| u32::from(f == top.face_index)).collect();
            mesh.attrs.set_column(dittomesh_core::AttrDomain::Face, dittomesh_core::semantic::MATERIAL_SLOT, dittomesh_core::AttrColumn::U32(slots));

            let rest = dm_mat_stack_create(64, 64);
            assert_eq!(dm_mat_stack_material_slot(rest), -1);
            assert_eq!(down(rest).tri_index, top.tri_index);
            dm_mat_stack_set_material_slot(rest, 0);
            let lid = dm_mat_stack_clone(rest);
            assert_eq!(dm_mat_stack_material_slot(lid), 0);
            dm_mat_stack_set_material_slot(lid, 1);
            assert_eq!(down(lid).tri_index, top.tri_index);
            assert!((down(rest).pos_y + 1.0).abs() < 1e-4, "through the top, to the bottom");

            let layers = [rest, lid].map(|stack| dm_mat_stack_add_paint_layer(stack));
            let fill = |stack, layer| dm_mat_stack_polygon_fill_3d(stack, scene, id, layer, top.tri_index, 1, 0, 31, 0.8, 0.2, 0.4, 1.0, 0.1, 0.3, 0.5, 1.0);
            assert_eq!(fill(rest, layers[0]), 0);
            assert!(fill(lid, layers[1]) > 0);
            let dab = |stack, layer| dm_mat_stack_paint_3d_dab(stack, scene, id, layer, 0.0, 1.0, 0.0, 31, 0.8, 0.2, 0.4, 1.0, 0.1, 0.3, 0.5, 0.4, 1.0, 0, 0);
            assert_eq!(dab(rest, layers[0]), 0);
            assert!(dab(lid, layers[1]) > 0);

            let mut size = 0;
            let glb = dm_io_export_glb_scene_with_stacks(scene, id, std::ptr::null(), [rest, lid].as_ptr(), 2, 0, &mut size);
            assert!(!glb.is_null() && size > 1000);
            dm_bytes_free(glb, size);
            let mut report = DmDynaMeshReport::default();
            assert_eq!(dm_mesh_dynamesh_with_stacks(scene, id, 0.2, 0, 1.0, 0, 0, [rest, lid].as_ptr(), 2, &mut report), 1);
            assert_eq!(report.status, 0);
            assert!(down(lid).hit == 1 && (down(lid).pos_y - 1.0).abs() < 0.05);
            assert_eq!(dm_mesh_dynamesh(scene, id, 0.3, 0, 1.0, 0, 0, std::ptr::null_mut(), &mut report), 1);
            dm_mat_stack_destroy(rest);
            dm_mat_stack_destroy(lid);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn sculpt_layer_remove_move_and_set_active_update_stack_and_geometry() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            let l0 = dm_sculpt_layer_add(scene, id, b"Layer A".as_ptr(), 7);
            assert_eq!(l0, 0);
            {
                let mesh = (*scene).inner.get_mut(id).unwrap();
                mesh.geom.py[0] += 1.0;
            }
            assert_eq!(dm_sculpt_layer_record_active(scene, id), 1);

            let l1 = dm_sculpt_layer_add(scene, id, b"Layer B".as_ptr(), 7);
            assert_eq!(l1, 1);
            {
                let mesh = (*scene).inner.get_mut(id).unwrap();
                mesh.geom.py[0] += 2.0;
            }
            assert_eq!(dm_sculpt_layer_record_active(scene, id), 1);

            // Reorder Layer B (1) -> 0: active layer follows Layer B to index 0
            assert_eq!(dm_sculpt_layer_move(scene, id, 1, 0), 1);
            {
                let mesh = (*scene).inner.get(id).unwrap();
                assert_eq!(mesh.sculpt_layers.layers[0].name, "Layer B");
                assert_eq!(mesh.sculpt_layers.layers[1].name, "Layer A");
                assert_eq!(mesh.sculpt_layers.active_layer, Some(0));
            }

            // Switch active back to Layer A (index 1), then delete Layer B (index 0)
            assert_eq!(dm_sculpt_layer_set_active(scene, id, 1), 1);
            assert_eq!(dm_sculpt_layer_remove(scene, id, 0), 1);
            {
                let mesh = (*scene).inner.get(id).unwrap();
                assert_eq!(mesh.sculpt_layers.layers.len(), 1);
                assert_eq!(mesh.sculpt_layers.layers[0].name, "Layer A");
                assert_eq!(mesh.sculpt_layers.active_layer, Some(0));
                // Base + Layer A (+1.0) remains; Layer B (+2.0) was discarded!
                let base_y = mesh.sculpt_layers.base_py[0];
                assert!((mesh.geom.py[0] - (base_y + 1.0)).abs() < 1e-4);
            }

            // Deleting the last remaining layer restores base geometry cleanly
            assert_eq!(dm_sculpt_layer_remove(scene, id, 0), 1);
            {
                let mesh = (*scene).inner.get(id).unwrap();
                assert!(mesh.sculpt_layers.layers.is_empty());
                assert_eq!(mesh.sculpt_layers.active_layer, None);
                let base_y = mesh.sculpt_layers.base_py[0];
                assert!((mesh.geom.py[0] - base_y).abs() < 1e-4);
            }

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn multires_queries_and_shapekey_lifecycle_round_trip_cleanly() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);

            // Multires queries track added levels and active level switches.
            assert_eq!(dm_multires_level_count(scene, id), 0);
            assert_eq!(dm_multires_active_level(scene, id), 0);
            let lvl1 = dm_multires_add_level(scene, id);
            assert_eq!(lvl1, 1);
            // levels contains Level 0 (base) + Level 1 = 2 total levels.
            assert_eq!(dm_multires_level_count(scene, id), 2);
            assert_eq!(dm_multires_active_level(scene, id), 1);
            assert_eq!(dm_multires_switch_level(scene, id, 0), 1);
            assert_eq!(dm_multires_active_level(scene, id), 0);

            // Shape keys capture basis, blend, mute, bake mix, and remove cleanly.
            let sk_mesh = dm_mesh_create_cube(scene, 2.0);
            assert_eq!(dm_shapekey_capture_basis(scene, sk_mesh), 1);
            let base_y = (*scene).inner.get(sk_mesh).unwrap().geom.py[0];
            (*scene).inner.get_mut(sk_mesh).unwrap().geom.py[0] = base_y + 2.0;
            let k0 = dm_shapekey_add_from_current(scene, sk_mesh, b"Smile".as_ptr(), 5);
            assert_eq!(k0, 0);
            assert_eq!(dm_shapekey_count(scene, sk_mesh), 1);

            assert_eq!(dm_shapekey_set_weight(scene, sk_mesh, 0, 0.5), 1);
            assert_eq!(dm_shapekey_evaluate(scene, sk_mesh), 1);
            let y_half = (*scene).inner.get(sk_mesh).unwrap().geom.py[0];
            assert!((y_half - (base_y + 1.0)).abs() < 1e-4);

            let mut w = 0.0f32;
            let mut muted = 99u32;
            let mut buf = [0u8; 32];
            let nlen = dm_shapekey_get_info(scene, sk_mesh, 0, &mut w, &mut muted, buf.as_mut_ptr(), buf.len());
            assert_eq!(nlen, 5);
            assert_eq!(&buf[..5], b"Smile");
            assert!((w - 0.5).abs() < 1e-4);
            assert_eq!(muted, 0);

            let baked = dm_shapekey_bake_mix(scene, sk_mesh, b"HalfSmile".as_ptr(), 9);
            assert_eq!(baked, 1);
            assert_eq!(dm_shapekey_count(scene, sk_mesh), 2);

            assert_eq!(dm_shapekey_set_muted(scene, sk_mesh, 0, 1), 1);
            let y_muted = (*scene).inner.get(sk_mesh).unwrap().geom.py[0];
            assert!((y_muted - base_y).abs() < 1e-4);

            assert_eq!(dm_shapekey_remove(scene, sk_mesh, 1), 1);
            assert_eq!(dm_shapekey_remove(scene, sk_mesh, 0), 1);
            assert_eq!(dm_shapekey_count(scene, sk_mesh), 0);
            assert_eq!(dm_shapekey_reset_to_basis(scene, sk_mesh), 1);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn sculpt_auto_mask_cloth_color_filters_and_data_transfer_ffi_work_end_to_end() {
        unsafe {
            let scene = dm_scene_create();
            let grid = (*scene).inner.add_mesh(primitives::make_grid(2.0, 2.0, 4, 4));
            assert_eq!(dm_sculpt_get_auto_mask(scene, grid), 0);

            // Enable BOUNDARY_EDGES auto-mask (1 << 3 = 8) and sculpt across the whole plane.
            assert_eq!(dm_sculpt_set_auto_mask(scene, grid, AutoMaskFlags::BOUNDARY_EDGES.0), 1);
            assert_eq!(dm_sculpt_get_auto_mask(scene, grid), AutoMaskFlags::BOUNDARY_EDGES.0);

            let before_y = (*scene).inner.get(grid).unwrap().geom.py.clone();
            let params = DmBrushParams {
                kind: 0, // Draw
                falloff: 0,
                radius: 3.0,
                strength: 0.5,
                secondary: 0.0,
                invert: 0,
                symmetry: 0,
                radial_x: 0,
                radial_y: 0,
                radial_z: 0,
            };
            dm_sculpt_dab(scene, grid, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, &params);
            dm_sculpt_end_stroke(scene, grid);

            let mesh = (*scene).inner.get(grid).unwrap();
            let mut moved_interior = 0usize;
            let mut moved_boundary = 0usize;
            for v in 0..mesh.geom.vertex_count() {
                let x = mesh.geom.px[v].abs();
                let z = mesh.geom.pz[v].abs();
                let is_boundary = x > 0.99 || z > 0.99;
                let dy = (mesh.geom.py[v] - before_y[v]).abs();
                if is_boundary && dy > 1e-5 { moved_boundary += 1; }
                if !is_boundary && dy > 1e-4 { moved_interior += 1; }
            }
            assert_eq!(moved_boundary, 0, "BOUNDARY_EDGES auto-mask must keep all perimeter vertices pinned");
            assert!(moved_interior > 0, "Interior vertices must still sculpt freely");

            // Cloth filter (Inflate) and Color filter (Fill -> Brightness) + Undo.
            assert!(dm_sculpt_cloth_step(scene, grid, 1, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.25, 3) > 0);
            assert!(dm_sculpt_color_filter(scene, grid, 0, 0.2, 0.6, 0.9, 1.0, 1.0) > 0);
            assert!(dm_sculpt_color_filter(scene, grid, 1, 0.2, 0.0, 0.0, 0.0, 1.0) > 0);
            let c_after = (*scene).inner.get(grid).unwrap().attrs.color0_vertex().unwrap()[0];
            assert!((c_after[0] - 0.4).abs() < 1e-3, "expected Fill(0.2) + Brightness(+0.2) ~= 0.4, got {:?}", c_after);
            assert_eq!(dm_mesh_undo(scene, grid), 1);
            let c_undone = (*scene).inner.get(grid).unwrap().attrs.color0_vertex().unwrap()[0];
            assert!((c_undone[0] - 0.2).abs() < 1e-3, "undo should revert Brightness filter back to Fill(0.2)");

            // Cross-topology Data Transfer from colored grid -> denser 6x6 plane + Undo.
            let target = (*scene).inner.add_mesh(primitives::make_grid(2.0, 2.0, 6, 6));
            let matched = dm_mesh_transfer_data(scene, grid, target, 0x3F, 0.0);
            assert_eq!(matched as usize, (*scene).inner.get(target).unwrap().geom.vertex_count());
            let tc0 = (*scene).inner.get(target).unwrap().attrs.color0_vertex().unwrap()[0];
            assert!((tc0[0] - 0.2).abs() < 1e-2 && (tc0[2] - 0.9).abs() < 1e-2, "transferred COLOR0 mismatch: {:?}", tc0);
            assert_eq!(dm_mesh_undo(scene, target), 1);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn a_live_preview_is_packed_like_a_stack() {
        unsafe {
            let stack = dm_mat_stack_create(256, 256);
            let fill = dm_mat_stack_add_fill_layer(stack, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5, 0.5);
            let (mut base, mut aorm) = (vec![0i32; 64 * 64], vec![0i32; 64 * 64]);
            let (mut rects, mut channels) = ([0i32; 16], 0i32);
            let mut show = |full: i32| {
                let mut size = [0; 2];
                let small = dm_mat_stack_live_preview(stack, 64, size.as_mut_ptr());
                assert_eq!(size, [64, 64]);
                let count = dm_mat_stack_pack_dirty_pbr_tiles_argb_flipped(
                    small, base.as_mut_ptr(), aorm.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(),
                    64 * 64, full, rects.as_mut_ptr(), 4, &mut channels,
                );
                (count, base[64 * 32 + 32] as u32 & 0x00FF_FFFF)
            };
            assert_eq!(show(1), (1, 0x00FF_0000));
            (*stack).inner.get_layer_mut(fill).unwrap().visible = false;
            let (count, hidden) = show(0);
            assert!(count == 1 && hidden != 0x00FF_0000);
            assert_eq!(show(0).0, 0, "Nothing changed since");
            let awake = dm_mat_stack_memory(stack);
            dm_mat_stack_rest(stack);
            assert!(dm_mat_stack_memory(stack) < awake / 4);
            let (mut w, mut h) = (0, 0);
            assert!(!dm_mat_stack_channel_ptr(stack, 0, &mut w, &mut h).is_null());
            assert_eq!((w, h), (256, 256), "Reading a resting stack blends it first");
            assert!(dm_mat_stack_live_preview(stack, 0, std::ptr::null_mut()).is_null());
            assert!((*stack).preview.is_none());
            dm_mat_stack_destroy(stack);
        }
    }

    #[test]
    fn brushed_copper_material_ribbon_caches_stamp_and_benchmarks_2k_dabs() {
        unsafe {
            let scene = dm_scene_create();
            let mesh_id = dm_mesh_create_uv_sphere(scene, 1.0, 32, 24);
            let stack = dm_mat_stack_create(2048, 2048);
            let layer = dm_mat_stack_add_paint_layer(stack);
            assert_eq!(dm_mat_stack_sync_uv_gutter(stack, scene, mesh_id), 1);

            let tex_w = 256u32;
            let tex_h = 256u32;
            let tex_n = (tex_w * tex_h) as usize;
            let mut copper_base = vec![0i32; tex_n];
            let mut copper_aorm = vec![0i32; tex_n];
            let copper_emissive = vec![0i32; tex_n];
            let mut chrome_base = vec![0i32; tex_n];
            let mut chrome_aorm = vec![0i32; tex_n];
            for y in 0..tex_h {
                for x in 0..tex_w {
                    let i = (y * tex_w + x) as usize;
                    let streak = ((y * 13 + (x >> 3)) & 0x1F) as u32;
                    let cr = (184 + streak).min(255);
                    let cg = (102 + (streak >> 1)).min(255);
                    let cb = (68 + (streak >> 2)).min(255);
                    copper_base[i] = ((0xFFu32 << 24) | (cr << 16) | (cg << 8) | cb) as i32;
                    let ht = 120 + streak;
                    let ao = 255u32;
                    let rg = 64 + (31 - streak);
                    let mt = 240u32;
                    copper_aorm[i] = ((ht << 24) | (ao << 16) | (rg << 8) | mt) as i32;

                    let gr = (210 + (streak >> 1)).min(255);
                    chrome_base[i] = ((0xFFu32 << 24) | (gr << 16) | (gr << 8) | gr) as i32;
                    chrome_aorm[i] = ((128u32 << 24) | (255u32 << 16) | (24u32 << 8) | 255u32) as i32;
                }
            }

            assert_eq!(dm_mat_stack_begin_paint_stroke(stack, layer), 1);
            let dabs = 30usize;
            let mut total_hits = 0u32;
            let t0 = std::time::Instant::now();
            for d in 0..dabs {
                let ang = -0.6 + (d as f32 / dabs as f32) * 1.2;
                let p0 = [ang.sin(), 0.05 * (d as f32 * 0.3).sin(), ang.cos()];
                let ang2 = ang + 0.03;
                let p1 = [ang2.sin(), 0.05 * ((d + 1) as f32 * 0.3).sin(), ang2.cos()];
                let pts = [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]];
                let hits = dm_mat_stack_paint_3d_material_ribbon(
                    stack, scene, mesh_id, layer, pts.as_ptr(), 2, 31,
                    1.0, 1.0, 1.0, 1.0, 0.95, 0.25, 0.5, 0.14, 0.85,
                    0, 0, 0.0, 0.0, 0.0, 1, 1, 0, 2.0,
                    tex_w, tex_h, copper_base.as_ptr(), copper_aorm.as_ptr(), copper_emissive.as_ptr(),
                );
                total_hits += hits;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let ms_per_dab = elapsed_ms / dabs as f64;
            eprintln!(
                "[perf] 30 brushed-copper 256x256 material dabs on 2048x2048 stack: total={elapsed_ms:.2} ms, {ms_per_dab:.3} ms/dab, hits={total_hits}"
            );
            assert!(total_hits > 0, "30 dabs on UV sphere must paint texels");
            assert_eq!(
                (*stack).brush_stamp_unpack_count,
                1,
                "30 consecutive dabs of the same material must unpack only ONCE (29 cache hits)"
            );
            assert_eq!(dm_mat_stack_end_paint_stroke(stack), 1);

            // Recorded stroke must share Arc<PbrTextureSet> with cached stamp (no 7.34 MB clone).
            let cached_arc = &(*stack).cached_brush_stamp.as_ref().expect("cached stamp").1.source;
            let rec_arc = (*stack)
                .inner
                .stroke_records()
                .last()
                .and_then(|s| s.maps.clone())
                .expect("recorded stroke maps");
            assert!(std::sync::Arc::ptr_eq(cached_arc, &rec_arc));

            // Switching to a second material cleanly invalidates the fingerprint and unpacks once more.
            let pts = [0.0f32, 0.0, 1.0, 0.05, 0.0, 0.998];
            let hits2 = dm_mat_stack_paint_3d_material_ribbon(
                stack, scene, mesh_id, layer, pts.as_ptr(), 2, 31,
                1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.5, 0.14, 0.85,
                0, 0, 0.0, 0.0, 0.0, 1, 1, 0, 2.0,
                tex_w, tex_h, chrome_base.as_ptr(), chrome_aorm.as_ptr(), std::ptr::null(),
            );
            assert!(hits2 > 0);
            assert_eq!(
                (*stack).brush_stamp_unpack_count,
                2,
                "Switching to a second material must trigger exactly one additional unpack"
            );

            // Explicitly set brush material maps ONCE and paint via DM_USE_CACHED_BRUSH_STAMP (zero pointer reads / zero unpacks).
            assert_eq!(
                dm_mat_stack_set_brush_material_maps(
                    stack,
                    tex_w,
                    tex_h,
                    copper_base.as_ptr(),
                    copper_aorm.as_ptr(),
                    copper_emissive.as_ptr(),
                ),
                1
            );
            assert_eq!((*stack).brush_stamp_unpack_count, 3);
            let hits3 = dm_mat_stack_paint_3d_material_ribbon(
                stack,
                scene,
                mesh_id,
                layer,
                pts.as_ptr(),
                2,
                31,
                1.0,
                1.0,
                1.0,
                1.0,
                0.95,
                0.25,
                0.5,
                0.14,
                0.85,
                0,
                0,
                0.0,
                0.0,
                0.0,
                1,
                1,
                0,
                2.0,
                DM_USE_CACHED_BRUSH_STAMP,
                0,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
            );
            assert!(hits3 > 0);
            assert_eq!(
                (*stack).brush_stamp_unpack_count,
                3,
                "DM_USE_CACHED_BRUSH_STAMP must reuse cached stamp with zero unpacking"
            );
            assert_eq!(
                dm_mat_stack_set_brush_material_maps(stack, 0, 0, std::ptr::null(), std::ptr::null(), std::ptr::null()),
                1
            );
            assert!((*stack).cached_brush_stamp.is_none());

            dm_mat_stack_destroy(stack);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn selection_invariant_ffi_enforces_allowed_meshes_domains_and_marquee_exclusivity() {
        unsafe {
            assert_eq!(dm_scene_enforce_selection_invariant(std::ptr::null_mut(), std::ptr::null(), 0, -1), 0);

            let scene = dm_scene_create();
            let a = dm_mesh_create_cube(scene, 2.0);
            let b = dm_mesh_create_cube(scene, 2.0);

            // Seed mixed vert/edge/face selections + Edit mode on both meshes.
            for id in [a, b] {
                assert_eq!(dm_mesh_set_mode(scene, id, 1), 1);
                assert_eq!(dm_edit_set_selected(scene, id, 0, 0, 1), 1);
                assert_eq!(dm_edit_set_selected(scene, id, 1, 0, 1), 1);
                assert_eq!(dm_edit_set_selected(scene, id, 1, 1, 1), 1);
                assert_eq!(dm_edit_set_selected(scene, id, 2, 0, 1), 1);
            }

            // (a) + (b): Allow only mesh `a` in Edge domain (1) -> `b` wiped & Object mode, `a` keeps edges only.
            let allowed = [a];
            let cleaned = dm_scene_enforce_selection_invariant(scene, allowed.as_ptr(), 1, 1);
            assert_eq!(cleaned, 2);
            {
                let ma = (*scene).inner.get(a).unwrap();
                assert_eq!(ma.mode, MeshMode::Edit);
                assert_eq!(ma.attrs.vert_select.count_ones(), 0);
                assert_eq!(ma.attrs.edge_select.count_ones(), 2);
                assert_eq!(ma.attrs.face_select.count_ones(), 0);

                let mb = (*scene).inner.get(b).unwrap();
                assert_eq!(mb.mode, MeshMode::Object);
                assert_eq!(mb.attrs.vert_select.count_ones(), 0);
                assert_eq!(mb.attrs.edge_select.count_ones(), 0);
                assert_eq!(mb.attrs.face_select.count_ones(), 0);
            }

            // (d): Clean second call returns 0 and leaves attribute_generation untouched on both meshes.
            let gen_a = (*scene).inner.get(a).unwrap().dirty.attribute_generation;
            let gen_b = (*scene).inner.get(b).unwrap().dirty.attribute_generation;
            assert_eq!(dm_scene_enforce_selection_invariant(scene, allowed.as_ptr(), 1, 1), 0);
            assert_eq!((*scene).inner.get(a).unwrap().dirty.attribute_generation, gen_a);
            assert_eq!((*scene).inner.get(b).unwrap().dirty.attribute_generation, gen_b);

            // (e): dm_select_box_ndc in Edge domain clears pre-existing vert & face selections.
            assert_eq!(dm_edit_set_selected(scene, a, 0, 0, 1), 1);
            assert_eq!(dm_edit_set_selected(scene, a, 2, 0, 1), 1);
            let id16 = Mesh::IDENTITY_MAT4;
            let edges_hit = dm_select_box_ndc(scene, a, id16.as_ptr(), 1, -1.5, -1.5, 1.5, 1.5, 0, 1);
            assert!(edges_hit > 0);
            {
                let ma = (*scene).inner.get(a).unwrap();
                assert_eq!(ma.attrs.vert_select.count_ones(), 0);
                assert_eq!(ma.attrs.face_select.count_ones(), 0);
                assert_eq!(ma.attrs.edge_select.count_ones() as u32, edges_hit);
            }

            // (c): allowed_domain = -1 (None / Object mode) wipes all domains and resets Edit -> Object.
            let cleaned_all = dm_scene_enforce_selection_invariant(scene, allowed.as_ptr(), 1, -1);
            assert_eq!(cleaned_all, 1);
            {
                let ma = (*scene).inner.get(a).unwrap();
                assert_eq!(ma.mode, MeshMode::Object);
                assert_eq!(ma.attrs.vert_select.count_ones(), 0);
                assert_eq!(ma.attrs.edge_select.count_ones(), 0);
                assert_eq!(ma.attrs.face_select.count_ones(), 0);
            }
            assert_eq!(dm_scene_enforce_selection_invariant(scene, std::ptr::null(), 0, -1), 0);

            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn take_upload_hands_out_the_whole_mesh_once_and_then_only_changes() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_icosphere(scene, 1.0, 4);
            let mut up = std::mem::zeroed::<DmMeshUpload>();
            assert_eq!(dm_mesh_take_upload(scene, id, 0, &mut up), 1);
            assert_eq!((up.mode, up.run_count, up.vertex_range_count), (2, 1, 0));
            assert_eq!(slice::from_raw_parts(up.runs, 1)[0].index_count, up.index_count);
            let indices = slice::from_raw_parts(up.indices, up.index_count as usize);
            assert!(indices.iter().all(|&i| i < up.vertex_count));

            let held = up.state;
            assert_eq!(dm_mesh_take_upload(scene, id, held, &mut up), 1);
            assert_eq!((up.mode, up.state), (0, held));

            assert_eq!(dm_mesh_take_upload(scene, id, held + 1000, &mut up), 1);
            assert_eq!(up.mode, 2, "a state this mesh never had");
            assert_eq!(dm_mesh_take_upload(scene, id + 1000, 0, &mut up), 0);
            assert_eq!(std::mem::size_of::<DmMeshUpload>(), 72);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn a_program_reads_the_materials_of_a_file_and_lets_go_of_them() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            let mut out = DmImportedMaterial::default();
            assert_eq!(dm_mesh_imported_material(scene, id, 0, &mut out), 0, "not from a file");
            let materials = dittomesh_core::io_scene::ImportedMaterials {
                slots: vec![Some(dittomesh_core::io_scene::ImportedMaterial { roughness: 0.25, normal_picture: Some(0), ..Default::default() })],
                pictures: std::sync::Arc::new(vec![dittomesh_core::io_scene::ImportedPicture { name: "bark.jpg".into(), bytes: vec![1, 2, 3] }]),
            };
            (*scene).inner.get_mut(id).unwrap().imported_materials = materials;
            assert_eq!(std::mem::size_of::<DmImportedMaterial>(), 68);
            assert_eq!(dm_mesh_imported_material(scene, id, 0, &mut out), 1);
            assert_eq!((out.roughness, out.opaque, out.normal_picture, out.base_picture), (0.25, 1, 0, -1));
            assert_eq!(dm_mesh_imported_material(scene, id, 1, &mut out), 0);

            let (mut length, mut name) = (0, [0u8; 16]);
            let bytes = dm_mesh_imported_picture(scene, id, 0, &mut length);
            assert_eq!(slice::from_raw_parts(bytes, length), [1, 2, 3]);
            assert!(dm_mesh_imported_picture(scene, id, 1, &mut length).is_null());
            let written = dm_mesh_imported_picture_name(scene, id, 0, name.as_mut_ptr(), 16) as usize;
            assert_eq!(&name[..written], b"bark.jpg");

            dm_mesh_forget_imported_materials(scene, id);
            assert_eq!(dm_mesh_imported_material(scene, id, 0, &mut out), 0);
            assert!(dm_mesh_imported_picture(scene, id, 0, &mut length).is_null());
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn exported_files_show_the_live_modifiers_and_the_scene_keeps_them() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_icosphere(scene, 1.0, 1);
            (*scene).inner.get_mut(id).unwrap().material_names = vec!["Clay".into()];
            let plain = (*scene).inner.get(id).unwrap().geom.tri_count();
            dm_modifier_add_mirror(scene, id, 0, 0, 0.0);
            let shown = (*scene).inner.get(id).unwrap().evaluate_modifiers().geom.tri_count();
            assert_ne!(shown, plain);
            type Export = unsafe extern "C" fn(*const DmScene, u64, *const DmSkeleton, *mut usize) -> *mut u8;
            type Import = unsafe extern "C" fn(*mut DmScene, *const u8, usize, *mut *mut DmSkeleton) -> u64;
            let formats: [(Export, Import); 4] = [
                (dm_io_export_glb_scene, dm_io_import_glb_scene),
                (dm_io_export_usda, dm_io_import_usda),
                (dm_io_export_fbx_ascii, dm_io_import_fbx_auto),
                (dm_io_export_fbx_binary, dm_io_import_fbx_auto),
            ];
            for (export, import) in formats {
                let mut length = 0;
                let bytes = export(scene, id, std::ptr::null(), &mut length);
                let back = import(scene, bytes, length, std::ptr::null_mut());
                assert_eq!((*scene).inner.get(back).unwrap().geom.tri_count(), shown);
                dm_bytes_free(bytes, length);
            }
            let mut length = 0;
            let bytes = dm_mesh_export_stl(scene, id, &mut length);
            assert_eq!(length, 84 + shown * 50);
            dm_bytes_free(bytes, length);
            assert_eq!((*scene).inner.get(id).unwrap().geom.tri_count(), plain);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn files_have_the_bones_where_they_are_posed_and_only_those_of_the_mesh() {
        unsafe {
            let scene = dm_scene_create();
            let bound = dm_mesh_create_cube(scene, 2.0);
            let loose = dm_mesh_create_cube(scene, 2.0);
            let skel = dm_skeleton_create();
            dm_skeleton_add_bone(skel, -1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            dm_skeleton_add_bone(skel, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
            assert_eq!(dm_skeleton_compute_heat_weights(skel, scene, bound, 6), 1);
            let half = std::f32::consts::FRAC_1_SQRT_2;
            dm_skeleton_set_pose_trs(skel, 0, 0.0, 0.0, 0.0, 0.0, 0.0, half, half, 1.0, 1.0, 1.0);
            assert_eq!(dm_skeleton_evaluate_and_skin(skel, scene, bound, 1), 1);
            let elbow = (*skel).inner.evaluate().world_transforms[1].translation;
            assert!(elbow[1] < -0.9, "the arm lies down: {elbow:?}");
            for mesh in [bound, loose] {
                let mut length = 0;
                let bytes = dm_io_export_glb_scene(scene, mesh, skel, &mut length);
                let mut read = std::ptr::null_mut();
                assert_ne!(dm_io_import_glb_scene(scene, bytes, length, &mut read), 0);
                dm_bytes_free(bytes, length);
                assert_eq!(read.is_null(), mesh == loose);
                if !read.is_null() {
                    let head = (&(*read).inner.bones)[1].head;
                    assert!(head.iter().zip(elbow).all(|(a, b)| (a - b).abs() < 1e-4), "{head:?} instead of {elbow:?}");
                    dm_skeleton_destroy(read);
                }
            }
            dm_skeleton_destroy(skel);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn a_clip_plays_and_files_have_it_with_the_mesh_at_rest() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            let skel = dm_skeleton_create();
            dm_skeleton_add_bone(skel, -1, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            dm_skeleton_add_bone(skel, 0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
            assert_eq!(dm_skeleton_compute_heat_weights(skel, scene, id, 6), 1);
            assert_eq!((dm_skeleton_clip_count(skel), dm_skeleton_show_clip(skel, scene, id, 0, 0.0)), (0, 0));
            let mut clip = dittomesh_core::RigAction::new("Lift");
            for (time, height) in [(0.0, 0.0), (2.0, 4.0)] {
                clip.add_keyframe(time, 0, [0.0, height, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 3], dittomesh_core::KeyframeInterp::Linear);
            }
            (*skel).inner.actions.push(std::sync::Arc::new(clip));
            // Lying down, which the files have as a pose of the bones, not as the shape of the mesh.
            let half = std::f32::consts::FRAC_1_SQRT_2;
            dm_skeleton_set_pose_trs(skel, 1, 0.0, 0.0, 0.0, 0.0, 0.0, half, half, 1.0, 1.0, 1.0);
            assert_eq!(dm_skeleton_evaluate_and_skin(skel, scene, id, 1), 1);
            let shape = |id: u64| (*scene).inner.get(id).unwrap().geom.py.clone();
            let lying = shape(id);

            let mut name = [0u8; 16];
            let length = dm_skeleton_get_clip_name(skel, 0, name.as_mut_ptr(), 16) as usize;
            assert_eq!((&name[..4], length >= 4, dm_skeleton_get_clip_length(skel, 0)), (&b"Lift"[..], true, 2.0));
            let mut bones = [0.0f32; 12];
            assert_eq!(dm_skeleton_eval_clip_bones(skel, 0, 1.0, bones.as_mut_ptr(), 1), 2);
            assert_eq!(bones, [0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "no more than there is room for");

            assert_eq!(dm_skeleton_show_clip(skel, scene, id, 0, 1.0), 1);
            assert!(shape(id).iter().zip(&lying).all(|(a, b)| (a - b - 2.0).abs() < 0.5), "{:?} above {lying:?}", shape(id));
            type Export = unsafe extern "C" fn(*const DmScene, u64, *const DmSkeleton, *mut usize) -> *mut u8;
            type Import = unsafe extern "C" fn(*mut DmScene, *const u8, usize, *mut *mut DmSkeleton) -> u64;
            let formats: [(Export, Import); 3] = [
                (dm_io_export_glb_scene, dm_io_import_glb_scene),
                (dm_io_export_fbx_ascii, dm_io_import_fbx_auto),
                (dm_io_export_fbx_binary, dm_io_import_fbx_auto),
            ];
            for (export, import) in formats {
                let mut length = 0;
                let bytes = export(scene, id, skel, &mut length);
                let mut read = std::ptr::null_mut();
                let back = import(scene, bytes, length, &mut read);
                dm_bytes_free(bytes, length);
                assert_eq!(dm_skeleton_clip_count(read), 1);
                let mut there = [0.0f32; 12];
                dm_skeleton_eval_clip_bones(read, 0, 1.0, there.as_mut_ptr(), 2);
                assert!((there[7] - 2.0).abs() < 1e-4, "{there:?}");
                assert_eq!(dm_skeleton_show_clip(read, scene, back, 0, 0.0), 1);
                dm_skeleton_destroy(read);
            }
            assert_eq!(dm_mesh_end_clip(scene, id), 1);
            assert_eq!((dm_mesh_end_clip(scene, id), shape(id)), (0, lying));
            dm_skeleton_destroy(skel);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn an_edge_is_read_by_the_id_that_picking_returns() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 1.0);
            dm_mesh_set_mode(scene, id, 1);
            dm_edit_flip_normals(scene, id);
            let (mut ends, mut selected) = ([0u32; 2], 0u32);
            let slots = (*scene).inner.get(id).unwrap().topo.as_ref().unwrap().total_edge_slots() as u32;
            let edges: Vec<u32> = (0..slots).filter(|&e| dm_mesh_edge(scene, id, e, ends.as_mut_ptr(), &mut selected) == 1).collect();
            assert_eq!(edges.len(), 12);
            let last = edges[11];
            assert_eq!(dm_edit_set_selected(scene, id, 1, last, 1), 1);
            for &e in &edges {
                assert_eq!(dm_mesh_edge(scene, id, e, ends.as_mut_ptr(), &mut selected), 1);
                assert_eq!(selected, u32::from(e == last));
                let geom = &(*scene).inner.get(id).unwrap().geom;
                let [a, b] = ends.map(|v| geom.vertex_pos(v));
                assert_eq!((0..3).filter(|&k| a[k] != b[k]).count(), 1, "the ends of a cube's edge");
            }
            assert_eq!(dm_mesh_edge(scene, id, slots, std::ptr::null_mut(), std::ptr::null_mut()), 0);
            dm_scene_destroy(scene);
        }
    }

    #[test]
    fn previews_count_and_write_lines() {
        unsafe {
            let scene = dm_scene_create();
            let id = dm_mesh_create_cube(scene, 2.0);
            let edge = u32::MAX;
            assert_eq!(dm_preview_loop_cut(scene, id, edge, 2, 0.0, std::ptr::null_mut(), 0), 0);
            assert_eq!(dm_edit_set_selected(scene, id, 1, 0, 1), 1);
            let mut lines = [9.0f32; 13];
            assert_eq!(dm_preview_loop_cut(scene, id, edge, 2, 0.0, lines.as_mut_ptr(), 2), 8);
            assert!(lines[..12].iter().all(|x| x.abs() <= 1.0) && lines[12] == 9.0);
            lines = [9.0; 13];
            assert_eq!(dm_preview_edge_slide(scene, id, 0.5, 1, 0, lines.as_mut_ptr(), 1), 1);
            assert!(lines[..6] != lines[6..12] && lines[..12].iter().all(|x| x.abs() <= 1.0) && lines[12] == 9.0);
            assert_eq!(dm_preview_vertex_slide(scene, id, 0.5, 0.0, 0.0, 0.0, 1, std::ptr::null_mut(), 0), 0);
            dm_scene_destroy(scene);
        }
    }
}

/// The paint of a stack as it is now. Serialize it with `dm_paint_snapshot_serialize` on any thread, also while the stack is
/// painted on, and free it with `dm_paint_snapshot_destroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_mat_stack_snapshot(stack: *const DmMaterialStack) -> *mut DmPaintSnapshot {
    catch_ffi_panic("dm_mat_stack_snapshot", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    let Some(stack) = (unsafe { stack.as_ref() }) else {
        set_last_error("Missing material stack");
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(DmPaintSnapshot { inner: stack.inner.snapshot() }))
})
}

pub struct DmPaintSnapshot {
    inner: dittomesh_core::material_layers::PaintSnapshot,
}

/// The same bytes as `dm_mat_stack_serialize` gave when the snapshot was taken. Leaves the shared threads to the brush.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_paint_snapshot_serialize(snapshot: *const DmPaintSnapshot, out_len: *mut usize) -> *mut u8 {
    catch_ffi_panic("dm_paint_snapshot_serialize", FfiFallback::ffi_fallback(), || {
    clear_last_error();
    if out_len.is_null() { return std::ptr::null_mut(); }
    unsafe { *out_len = 0 };
    let Some(snapshot) = (unsafe { snapshot.as_ref() }) else {
        set_last_error("Missing paint snapshot");
        return std::ptr::null_mut();
    };
    let _background = dittomesh_core::pool::background();
    into_boxed_c_bytes(snapshot.inner.to_archive(), out_len)
})
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn dm_paint_snapshot_destroy(snapshot: *mut DmPaintSnapshot) {
    if !snapshot.is_null() {
        drop(unsafe { Box::from_raw(snapshot) });
    }
}

#[cfg(test)]
mod paint_snapshot_tests {
    use super::*;

    #[test]
    fn a_paint_snapshot_is_archived_like_its_stack() {
        unsafe {
            let stack = dm_mat_stack_create(64, 64);
            let bytes = |ptr: *mut u8, len: usize| {
                assert!(!ptr.is_null());
                let copy = slice::from_raw_parts(ptr, len).to_vec();
                dm_bytes_free(ptr, len);
                copy
            };
            let mut len = 0;
            let ptr = dm_mat_stack_serialize(stack, &mut len);
            let before = bytes(ptr, len);
            let snapshot = dm_mat_stack_snapshot(stack);
            // The stack may be gone by the time its paint is written.
            dm_mat_stack_destroy(stack);
            let ptr = dm_paint_snapshot_serialize(snapshot, &mut len);
            assert_eq!(bytes(ptr, len), before);
            dm_paint_snapshot_destroy(snapshot);
            assert!(dm_mat_stack_snapshot(std::ptr::null()).is_null());
            assert!(dm_paint_snapshot_serialize(std::ptr::null(), &mut len).is_null());
        }
    }
}

#[cfg(test)]
mod detail_scale_tests {
    use super::*;

    #[test]
    fn the_remesh_brush_sets_the_detail_in_world_units_on_a_scaled_mesh() {
        let count = |scale: f32| {
            let mut mesh = dittomesh_core::primitives::make_icosphere(1.0 / scale, 4);
            let mut transform = Mesh::IDENTITY_MAT4;
            for axis in 0..3 {
                transform[axis * 5] = scale;
            }
            mesh.transform = transform;
            let mut scene = DmScene { inner: Scene::new(), read_skeletons: Default::default() };
            let id = scene.inner.add_mesh(mesh);
            let params = DmBrushParams {
                kind: BrushKind::Remesh as u32, falloff: 0, radius: 0.5, strength: 1.0, secondary: 0.05,
                invert: 0, symmetry: 0, radial_x: 1, radial_y: 1, radial_z: 1,
            };
            unsafe {
                dm_sculpt_begin_stroke(&raw mut scene, id, params.kind, 0.0, 0.0, 1.0);
                for _ in 0..6 {
                    dm_sculpt_dab(&raw mut scene, id, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, &raw const params);
                }
                dm_sculpt_end_stroke(&raw mut scene, id);
            }
            scene.inner.get_mut(id).unwrap().geom.tri_count()
        };
        let (plain, scaled) = (count(1.0), count(4.0));
        assert!(plain.abs_diff(scaled) * 20 < plain, "{plain} and {scaled} triangles");
    }
}
