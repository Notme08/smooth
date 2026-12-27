//! Realtime desktop backdrop capture via DXGI Desktop Duplication (for Windows 10 live glass).
use crate::image::Pixels;
use crate::Post;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use windows::core::*;
use windows::Win32::Foundation::{E_ACCESSDENIED, HMODULE};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8X8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::*;

/// Target capture interval (~16 FPS).
const INTERVAL: Duration = Duration::from_millis(62);
/// Box-blur radius on the downsampled (~1/3 scale) frame.
const BLUR_RADIUS: usize = 2;
/// Consecutive transient failures before falling back to static wallpaper on a monitor.
const MAX_RETRIES: u32 = 5;
/// Maximum dimension of the downsampled backdrop buffer.
const MAX_DIM: f32 = 540.0;
/// Vibrancy boost applied after blurring to match Windows 11 Acrylic.
const SATURATION: f32 = 1.45;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    pub monitor: isize,
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// One or more fresh blurred frames are ready; call `Capturer::take_frames`.
    Frame,
    /// Capture is unavailable on this monitor; fall back to static wallpaper.
    /// The boolean is `true` when the failure is permanent (unsupported output).
    Fallback(isize, bool),
}

struct Shared {
    targets: Vec<Target>,
    version: u64,
    reset_gen: u64,
    frames: HashMap<isize, Pixels>,
    stop: bool,
}

pub struct Capturer {
    shared: Arc<(Mutex<Shared>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Capturer {
    pub fn start(post: Post<Event>) -> Capturer {
        let shared = Arc::new((Mutex::new(Shared { targets: vec![], version: 0, reset_gen: 0, frames: HashMap::new(), stop: false }), Condvar::new()));
        let state = shared.clone();
        let worker = std::thread::Builder::new().name("live-glass".into()).stack_size(512 * 1024).spawn(move || run(state, post)).ok();
        Capturer { shared, worker }
    }

    pub fn set_targets(&self, targets: Vec<Target>) {
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap();
        if s.targets != targets {
            let keep: HashSet<isize> = targets.iter().map(|t| t.monitor).collect();
            s.frames.retain(|id, _| keep.contains(id));
            s.targets = targets;
            s.version = s.version.wrapping_add(1);
            cv.notify_one();
        }
    }

    pub fn reset_failed(&self) {
        let (lock, cv) = &*self.shared;
        let mut s = lock.lock().unwrap();
        s.reset_gen = s.reset_gen.wrapping_add(1);
        s.version = s.version.wrapping_add(1);
        cv.notify_one();
    }

    pub fn take_frames(&self) -> Vec<(isize, Pixels)> {
        let (lock, _) = &*self.shared;
        lock.lock().unwrap().frames.drain().collect()
    }
}

impl Drop for Capturer {
    fn drop(&mut self) {
        {
            let (lock, cv) = &*self.shared;
            let mut s = lock.lock().unwrap();
            s.stop = true;
            cv.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ErrorKind {
    Timeout,
    Transient,
    Permanent,
}

fn classify_error(code: HRESULT) -> ErrorKind {
    if code == DXGI_ERROR_WAIT_TIMEOUT {
        ErrorKind::Timeout
    } else if code == DXGI_ERROR_ACCESS_LOST || code == DXGI_ERROR_DEVICE_REMOVED || code == DXGI_ERROR_DEVICE_RESET || code == DXGI_ERROR_INVALID_CALL || code == E_ACCESSDENIED {
        ErrorKind::Transient
    } else {
        ErrorKind::Permanent
    }
}

pub fn scaled_dims(w: u32, h: u32) -> (u32, u32) {
    let (w, h) = (w.max(1), h.max(1));
    let k = (1.0 / 3.0_f32).min(MAX_DIM / w as f32).min(MAX_DIM / h as f32);
    (((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1))
}

/// Treat two raw downsampled frames as identical if every byte differs by at most 1.
fn frames_similar(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| x.abs_diff(y) <= 1)
}

/// Boost colour saturation on opaque BGRA pixels in place while preserving neutral greys.
fn boost_saturation(p: &mut Pixels, amount: f32) {
    let scale = (amount * 256.0).round() as i32;
    for px in p.bgra.as_chunks_mut::<4>().0 {
        let (b, g, r) = (px[0] as i32, px[1] as i32, px[2] as i32);
        let luma = (29 * b + 150 * g + 77 * r) >> 8;
        px[0] = (luma + (((b - luma) * scale) >> 8)).clamp(0, 255) as u8;
        px[1] = (luma + (((g - luma) * scale) >> 8)).clamp(0, 255) as u8;
        px[2] = (luma + (((r - luma) * scale) >> 8)).clamp(0, 255) as u8;
        px[3] = 255;
    }
}

/// Downsample a BGRA/BGRX buffer (with arbitrary `row_pitch`) directly into opaque premultiplied BGRA.
fn downsample_bgra(src: &[u8], row_pitch: usize, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Pixels {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let (dw, dh) = (dst_w.max(1) as usize, dst_h.max(1) as usize);
    let mut out = vec![0u8; dw * dh * 4];
    if sw == 0 || sh == 0 || row_pitch < sw * 4 {
        return Pixels { w: dw as u32, h: dh as u32, bgra: out };
    }
    for y in 0..dh {
        let y0 = y * sh / dh;
        let y1 = ((y + 1) * sh / dh).max(y0 + 1).min(sh);
        let y_step = if y1 - y0 >= 4 { 2 } else { 1 };
        for x in 0..dw {
            let x0 = x * sw / dw;
            let x1 = ((x + 1) * sw / dw).max(x0 + 1).min(sw);
            let x_step = if x1 - x0 >= 4 { 2 } else { 1 };
            let (mut b, mut g, mut r, mut n) = (0u32, 0u32, 0u32, 0u32);
            let mut yy = y0;
            while yy < y1 {
                let row = yy * row_pitch;
                let mut xx = x0;
                while xx < x1 {
                    let i = row + xx * 4;
                    if i + 2 < src.len() {
                        b += src[i] as u32;
                        g += src[i + 1] as u32;
                        r += src[i + 2] as u32;
                        n += 1;
                    }
                    xx += x_step;
                }
                yy += y_step;
            }
            let o = (y * dw + x) * 4;
            if let (Some(bv), Some(gv), Some(rv)) = (b.checked_div(n), g.checked_div(n), r.checked_div(n)) {
                out[o] = bv as u8;
                out[o + 1] = gv as u8;
                out[o + 2] = rv as u8;
            }
            // DXGI desktop textures can contain alpha 0; force opaque so D2D premultiplied drawing never blanks out.
            out[o + 3] = 255;
        }
    }
    Pixels { w: dw as u32, h: dh as u32, bgra: out }
}

struct FrameGuard(IDXGIOutputDuplication);
impl Drop for FrameGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.ReleaseFrame();
        }
    }
}

enum Grab {
    Frame(Pixels),
    Unchanged,
    Lost,
    Unsupported,
}

struct MonitorDupl {
    target: Target,
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    dupl: IDXGIOutputDuplication,
    staging: Option<(u32, u32, DXGI_FORMAT, ID3D11Texture2D)>,
    prev_raw: Option<Vec<u8>>,
}

impl MonitorDupl {
    fn open(target: &Target) -> Result<MonitorDupl> {
        unsafe {
            let factory: IDXGIFactory1 = CreateDXGIFactory1()?;
            // Prefer exact HMONITOR match first so virtual display adapters never shadow the real GPU output.
            for exact_monitor in [true, false] {
                let mut ai = 0u32;
                while let Ok(adapter) = factory.EnumAdapters1(ai) {
                    ai += 1;
                    let mut oi = 0u32;
                    while let Ok(output) = adapter.EnumOutputs(oi) {
                        oi += 1;
                        let Ok(desc) = output.GetDesc() else { continue };
                        if !desc.AttachedToDesktop.as_bool() {
                            continue;
                        }
                        let rect = desc.DesktopCoordinates;
                        let matched = if exact_monitor {
                            desc.Monitor.0 as isize == target.monitor
                        } else {
                            rect.left == target.x && rect.top == target.y && rect.right - rect.left == target.w && rect.bottom - rect.top == target.h
                        };
                        if !matched {
                            continue;
                        }
                        let mut device = None;
                        let mut context = None;
                        let adapter_base: IDXGIAdapter = adapter.cast()?;
                        D3D11CreateDevice(
                            Some(&adapter_base),
                            D3D_DRIVER_TYPE_UNKNOWN,
                            HMODULE::default(),
                            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                            None,
                            D3D11_SDK_VERSION,
                            Some(&mut device),
                            None,
                            Some(&mut context),
                        )?;
                        let device = device.ok_or_else(Error::empty)?;
                        let context = context.ok_or_else(Error::empty)?;
                        let output1: IDXGIOutput1 = output.cast()?;
                        let dupl = output1.DuplicateOutput(&device)?;
                        return Ok(MonitorDupl { target: target.clone(), device, context, dupl, staging: None, prev_raw: None });
                    }
                }
            }
            Err(Error::from(DXGI_ERROR_NOT_FOUND))
        }
    }

    fn ensure_staging(&mut self, w: u32, h: u32, format: DXGI_FORMAT) -> Result<ID3D11Texture2D> {
        if let Some((sw, sh, sf, tex)) = &self.staging {
            if *sw == w && *sh == h && *sf == format {
                return Ok(tex.clone());
            }
        }
        let desc = D3D11_TEXTURE2D_DESC {
            Width: w,
            Height: h,
            MipLevels: 1,
            ArraySize: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut out = None;
        unsafe { self.device.CreateTexture2D(&desc, None, Some(&mut out))? };
        let tex = out.ok_or_else(Error::empty)?;
        self.staging = Some((w, h, format, tex.clone()));
        Ok(tex)
    }

    fn grab(&mut self, timeout_ms: u32) -> Grab {
        let mut info = DXGI_OUTDUPL_FRAME_INFO::default();
        let mut resource = None;
        let acquire = unsafe { self.dupl.AcquireNextFrame(timeout_ms, &mut info, &mut resource) };
        if let Err(e) = acquire {
            return match classify_error(e.code()) {
                ErrorKind::Timeout => Grab::Unchanged,
                ErrorKind::Transient => Grab::Lost,
                ErrorKind::Permanent => Grab::Unsupported,
            };
        }
        let (w, h, staging) = {
            let _guard = FrameGuard(self.dupl.clone());
            if info.LastPresentTime == 0 && info.AccumulatedFrames == 0 {
                return Grab::Unchanged;
            }
            let Some(res) = resource else { return Grab::Unchanged };
            let Ok(tex) = res.cast::<ID3D11Texture2D>() else { return Grab::Unsupported };
            let mut desc = D3D11_TEXTURE2D_DESC::default();
            unsafe { tex.GetDesc(&mut desc) };
            if desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM && desc.Format != DXGI_FORMAT_B8G8R8X8_UNORM {
                return Grab::Unsupported;
            }
            let Ok(staging) = self.ensure_staging(desc.Width, desc.Height, desc.Format) else {
                return Grab::Lost;
            };
            unsafe { self.context.CopyResource(&staging, &tex) };
            (desc.Width, desc.Height, staging)
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        if unsafe { self.context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)) }.is_err() {
            return Grab::Lost;
        }
        let (dw, dh) = scaled_dims(w, h);
        let pitch = mapped.RowPitch as usize;
        let len = pitch.saturating_mul(h as usize);
        let mut pixels = if mapped.pData.is_null() || len == 0 {
            unsafe { self.context.Unmap(&staging, 0) };
            return Grab::Lost;
        } else {
            let slice = unsafe { std::slice::from_raw_parts(mapped.pData as *const u8, len) };
            downsample_bgra(slice, pitch, w, h, dw, dh)
        };
        unsafe { self.context.Unmap(&staging, 0) };
        if self.prev_raw.as_deref().is_some_and(|prev| frames_similar(prev, &pixels.bgra)) {
            return Grab::Unchanged;
        }
        self.prev_raw = Some(pixels.bgra.clone());
        pixels.blur(BLUR_RADIUS);
        boost_saturation(&mut pixels, SATURATION);
        Grab::Frame(pixels)
    }
}

fn run(shared: Arc<(Mutex<Shared>, Condvar)>, post: Post<Event>) {
    let mut dupls: HashMap<isize, MonitorDupl> = HashMap::new();
    let mut failed: HashSet<isize> = HashSet::new();
    let mut retries: HashMap<isize, (u32, Instant)> = HashMap::new();
    let mut last_reset = 0u64;

    loop {
        let loop_start = Instant::now();
        let (targets, version) = {
            let (lock, cv) = &*shared;
            let mut s = lock.lock().unwrap();
            loop {
                if s.stop {
                    return;
                }
                if s.reset_gen != last_reset {
                    last_reset = s.reset_gen;
                    failed.clear();
                    retries.clear();
                }
                let active: Vec<Target> = s.targets.iter().filter(|t| !failed.contains(&t.monitor)).cloned().collect();
                if !active.is_empty() {
                    break (active, s.version);
                }
                // Release DXGI/D3D resources immediately when nothing needs live capture.
                dupls.clear();
                s = cv.wait(s).unwrap();
            }
        };

        dupls.retain(|id, d| targets.iter().any(|t| t.monitor == *id && *t == d.target));
        let now = Instant::now();
        let active_count = targets.len().max(1);
        let timeout_ms = (INTERVAL.as_millis() as usize / active_count).clamp(10, INTERVAL.as_millis() as usize) as u32;
        let mut produced = false;

        for target in &targets {
            if failed.contains(&target.monitor) {
                continue;
            }
            if retries.get(&target.monitor).is_some_and(|(_, next_try)| now < *next_try) {
                continue;
            }
            if let std::collections::hash_map::Entry::Vacant(e) = dupls.entry(target.monitor) {
                match MonitorDupl::open(target) {
                    Ok(d) => {
                        e.insert(d);
                    }
                    Err(e) => {
                        handle_failure(target.monitor, classify_error(e.code()), &mut failed, &mut retries, &post);
                        continue;
                    }
                }
            }
            let grab = dupls.get_mut(&target.monitor).map(|d| d.grab(timeout_ms));
            match grab {
                Some(Grab::Frame(px)) => {
                    retries.remove(&target.monitor);
                    let (lock, _) = &*shared;
                    let mut s = lock.lock().unwrap();
                    if !s.stop && s.targets.iter().any(|t| t.monitor == target.monitor) {
                        s.frames.insert(target.monitor, px);
                        produced = true;
                    }
                }
                Some(Grab::Unchanged) => {}
                Some(Grab::Lost) => {
                    dupls.remove(&target.monitor);
                    handle_failure(target.monitor, ErrorKind::Transient, &mut failed, &mut retries, &post);
                }
                Some(Grab::Unsupported) => {
                    dupls.remove(&target.monitor);
                    handle_failure(target.monitor, ErrorKind::Permanent, &mut failed, &mut retries, &post);
                }
                None => {}
            }
        }

        if produced {
            post(Event::Frame);
        }

        let elapsed = loop_start.elapsed();
        if elapsed < INTERVAL {
            let (lock, cv) = &*shared;
            let s = lock.lock().unwrap();
            if !s.stop && s.version == version {
                let _ = cv.wait_timeout(s, INTERVAL - elapsed).unwrap();
            }
        }
    }
}

fn handle_failure(monitor: isize, kind: ErrorKind, failed: &mut HashSet<isize>, retries: &mut HashMap<isize, (u32, Instant)>, post: &Post<Event>) {
    match kind {
        ErrorKind::Timeout => {}
        ErrorKind::Permanent => {
            retries.remove(&monitor);
            if failed.insert(monitor) {
                post(Event::Fallback(monitor, true));
            }
        }
        ErrorKind::Transient => {
            let count = retries.get(&monitor).map_or(0, |(c, _)| *c) + 1;
            if count >= MAX_RETRIES {
                retries.remove(&monitor);
                if failed.insert(monitor) {
                    post(Event::Fallback(monitor, false));
                }
            } else {
                retries.insert(monitor, (count, Instant::now() + Duration::from_millis(250 * count as u64)));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_dims_clamps_and_preserves_aspect() {
        assert_eq!(scaled_dims(1920, 1080), (540, 304));
        assert_eq!(scaled_dims(1440, 900), (480, 300));
        assert_eq!(scaled_dims(3840, 2160), (540, 304));
        assert_eq!(scaled_dims(1080, 1920), (304, 540));
        assert_eq!(scaled_dims(2, 2), (1, 1));
    }

    #[test]
    fn frames_similar_detects_real_change_and_ignores_minor_jitter() {
        let a = vec![100, 120, 140, 255, 50, 60, 70, 255];
        let b = vec![101, 119, 140, 255, 51, 60, 69, 255];
        let c = vec![102, 120, 140, 255, 50, 60, 70, 255];
        assert!(frames_similar(&a, &b));
        assert!(!frames_similar(&a, &c));
        assert!(!frames_similar(&a, &a[..4]));
    }

    #[test]
    fn boost_saturation_preserves_gray_and_boosts_color() {
        let mut p = Pixels { w: 2, h: 1, bgra: vec![120, 120, 120, 128, 60, 100, 180, 0] };
        boost_saturation(&mut p, 1.45);
        assert_eq!(&p.bgra[0..4], &[120, 120, 120, 255]);
        assert!(p.bgra[6] > 180, "red channel should intensify: {}", p.bgra[6]);
        assert!(p.bgra[4] < 60, "blue channel should move away from luma: {}", p.bgra[4]);
        assert_eq!(p.bgra[7], 255);
    }

    #[test]
    fn downsample_bgra_averages_and_forces_opaque_alpha() {
        // 4x2 source with padded row pitch (20 bytes instead of 16) and alpha == 0.
        let src = [
            10, 20, 30, 0, 30, 40, 50, 0, 100, 110, 120, 0, 140, 150, 160, 0, 255, 255, 255, 255, // row 0 + pad
            10, 20, 30, 0, 30, 40, 50, 0, 100, 110, 120, 0, 140, 150, 160, 0, 255, 255, 255, 255, // row 1 + pad
        ];
        let p = downsample_bgra(&src, 20, 4, 2, 2, 1);
        assert_eq!((p.w, p.h), (2, 1));
        assert_eq!(p.bgra, vec![20, 30, 40, 255, 120, 130, 140, 255]);
    }

    #[test]
    fn classify_error_distinguishes_timeout_transient_and_permanent() {
        assert_eq!(classify_error(DXGI_ERROR_WAIT_TIMEOUT), ErrorKind::Timeout);
        assert_eq!(classify_error(DXGI_ERROR_ACCESS_LOST), ErrorKind::Transient);
        assert_eq!(classify_error(DXGI_ERROR_DEVICE_REMOVED), ErrorKind::Transient);
        assert_eq!(classify_error(DXGI_ERROR_DEVICE_RESET), ErrorKind::Transient);
        assert_eq!(classify_error(DXGI_ERROR_INVALID_CALL), ErrorKind::Transient);
        assert_eq!(classify_error(E_ACCESSDENIED), ErrorKind::Transient);
        assert_eq!(classify_error(DXGI_ERROR_UNSUPPORTED), ErrorKind::Permanent);
        assert_eq!(classify_error(DXGI_ERROR_NOT_CURRENTLY_AVAILABLE), ErrorKind::Permanent);
        assert_eq!(classify_error(DXGI_ERROR_SESSION_DISCONNECTED), ErrorKind::Permanent);
    }

    #[test]
    fn handle_failure_marks_transient_vs_permanent_fallback() {
        let events = Arc::new(Mutex::new(Vec::new()));
        let captured = events.clone();
        let post: Post<Event> = Arc::new(move |e| captured.lock().unwrap().push(e));
        let mut failed = HashSet::new();
        let mut retries = HashMap::new();
        for _ in 0..MAX_RETRIES {
            handle_failure(1, ErrorKind::Transient, &mut failed, &mut retries, &post);
        }
        assert_eq!(*events.lock().unwrap(), vec![Event::Fallback(1, false)]);
        handle_failure(2, ErrorKind::Permanent, &mut failed, &mut retries, &post);
        assert_eq!(*events.lock().unwrap(), vec![Event::Fallback(1, false), Event::Fallback(2, true)]);
    }
}
