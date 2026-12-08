//! Browser WebGPU/WASM entry point (`wasm32-unknown-unknown`) built with Trunk.

use crate::i18n::{Lang, TextKey};
use crate::panels::TaskProfile;
use crate::ui::RenderState;
use galecfd_geo::GeometryPreset;
use galecfd_gpu::{GpuContext, GpuError};
use std::sync::{mpsc, Arc, Mutex};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::platform::web::{EventLoopExtWebSys, WindowAttributesExtWebSys};
use winit::window::{Window, WindowId};

pub(crate) enum WebCommand {
    LoadMesh { name: String, bytes: Vec<u8> },
    SelectPreset(GeometryPreset),
    SetLang(Lang),
    SetProfile(TaskProfile),
    SetModulesCsv(String),
}

static PENDING_EVENTS: Mutex<Vec<WebCommand>> = Mutex::new(Vec::new());
static LAST_WEB_ERROR: Mutex<String> = Mutex::new(String::new());

pub(crate) fn take_pending_events() -> Vec<WebCommand> {
    match PENDING_EVENTS.lock() {
        Ok(mut guard) => std::mem::take(&mut *guard),
        Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
    }
}

fn push_event(cmd: WebCommand) {
    match PENDING_EVENTS.lock() {
        Ok(mut guard) => guard.push(cmd),
        Err(poisoned) => poisoned.into_inner().push(cmd),
    }
}

fn set_web_status(loading: bool, error_msg: Option<&str>) {
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };
    if let Some(el) = doc.get_element_by_id("loading-overlay") {
        let style = if loading {
            "display:flex"
        } else {
            "display:none"
        };
        let _ = el.set_attribute("style", style);
    }
    if let Some(toolbar) = doc.get_element_by_id("toolbar") {
        let style = if !loading && error_msg.is_none() {
            "display:flex"
        } else {
            "display:none"
        };
        let _ = toolbar.set_attribute("style", style);
    }
    if let Some(warn) = doc.get_element_by_id("webgpu-warning") {
        if let Some(msg) = error_msg {
            if let Ok(mut guard) = LAST_WEB_ERROR.lock() {
                *guard = msg.to_string();
            }
            if let Some(detail) = doc.get_element_by_id("webgpu-error-detail") {
                detail.set_text_content(Some(msg));
            }
            let _ = warn.set_attribute("style", "display:block");
        } else {
            let _ = warn.set_attribute("style", "display:none");
        }
    }
}

fn sync_canvas_backing_size() -> Option<web_sys::HtmlCanvasElement> {
    let win = web_sys::window()?;
    let doc = win.document()?;
    let canvas_el = doc.get_element_by_id("galecfd-canvas")?;
    let canvas = canvas_el.dyn_into::<web_sys::HtmlCanvasElement>().ok()?;
    let dpr = win.device_pixel_ratio().clamp(1.0, 3.0);
    let css_w = f64::from(canvas.client_width().max(300));
    let css_h = f64::from(canvas.client_height().max(200));
    let px_w = (css_w * dpr).round().max(1.0) as u32;
    let px_h = (css_h * dpr).round().max(1.0) as u32;
    if canvas.width() != px_w {
        canvas.set_width(px_w);
    }
    if canvas.height() != px_h {
        canvas.set_height(px_h);
    }
    Some(canvas)
}

pub(crate) fn trigger_file_input() {
    if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
        if let Some(el) = doc.get_element_by_id("stl-upload") {
            if let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() {
                input.click();
            }
        }
    }
}

pub(crate) fn download_text_file(filename: &str, mime: &str, text: &str) {
    let Some(win) = web_sys::window() else {
        return;
    };
    let Some(doc) = win.document() else {
        return;
    };
    let parts = js_sys::Array::new();
    parts.push(&JsValue::from_str(text));
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type(mime);
    let Ok(blob) = web_sys::Blob::new_with_str_sequence_and_options(&parts, &opts) else {
        return;
    };
    let Ok(url) = web_sys::Url::create_object_url_with_blob(&blob) else {
        return;
    };
    if let Ok(el) = doc.create_element("a") {
        if let Ok(a) = el.dyn_into::<web_sys::HtmlAnchorElement>() {
            a.set_href(&url);
            a.set_download(filename);
            a.click();
        }
    }
    let _ = web_sys::Url::revoke_object_url(&url);
}

pub(crate) fn download_csv(csv_text: &str) {
    download_text_file("galecfd_telemetry.csv", "text/csv;charset=utf-8;", csv_text);
}

pub(crate) fn download_project_json(filename: &str, json: &str) {
    download_text_file(filename, "application/json;charset=utf-8;", json);
}

pub(crate) fn download_rake_csv(csv_text: &str) {
    download_text_file("galecfd_line_rake.csv", "text/csv;charset=utf-8;", csv_text);
}

#[wasm_bindgen]
pub fn get_web_diagnostics() -> String {
    let err = LAST_WEB_ERROR.lock().map(|g| g.clone()).unwrap_or_default();
    let gpu_line = if err.is_empty() {
        "WebGPU Browser Context"
    } else {
        err.as_str()
    };
    crate::diagnostics::build_diagnostics_report(gpu_line, "WebGPU WASM Session")
}

fn preset_from_web_value(name: &str) -> Option<GeometryPreset> {
    match name {
        "naca0012" => Some(GeometryPreset::Naca0012),
        "naca2412" => Some(GeometryPreset::Naca2412),
        "naca4412" => Some(GeometryPreset::Naca4412),
        "slotted-flap" => Some(GeometryPreset::SlottedFlap),
        "sc2-0714" | "supercritical-sc20714" => Some(GeometryPreset::SupercriticalSc20714),
        "e387" | "eppler-e387" => Some(GeometryPreset::EpplerE387),
        "fpv-wing" => Some(GeometryPreset::FpvWing),
        "cooling-duct" => Some(GeometryPreset::CoolingDuct),
        "printer-duct-5015" => Some(GeometryPreset::PrinterDuct5015),
        "server-chassis-2u" => Some(GeometryPreset::ServerChassis2U),
        "cylinder" => Some(GeometryPreset::Cylinder),
        "ahmed25" => Some(GeometryPreset::Ahmed25),
        "ahmed25-stilts" => Some(GeometryPreset::Ahmed25Stilts),
        "ahmed35-stilts" => Some(GeometryPreset::Ahmed35Stilts),
        "cube" => Some(GeometryPreset::Cube),
        "flat-plate" | "flat-plate90" => Some(GeometryPreset::FlatPlate90),
        "sphere" => Some(GeometryPreset::Sphere),
        _ => None,
    }
}

pub(crate) fn sync_web_dom_language(lang: Lang) {
    crate::i18n::save_preferred_lang(lang);
    let Some(win) = web_sys::window() else {
        return;
    };
    let Some(doc) = win.document() else {
        return;
    };
    if let Some(root) = doc.document_element() {
        let _ = root.set_attribute("lang", lang.code());
    }
    doc.set_title(lang.tr(TextKey::WindowTitle));
    if let Some(el) = doc.get_element_by_id("toolbar-presets-label") {
        el.set_text_content(Some(lang.tr(TextKey::WebPresetsLabel)));
    }
    if let Some(el) = doc.get_element_by_id("stl-upload-label") {
        el.set_text_content(Some(lang.tr(TextKey::WebLoadCadLabel)));
    }
    if let Some(el) = doc.get_element_by_id("preset-select") {
        if let Ok(sel) = el.dyn_into::<web_sys::HtmlSelectElement>() {
            for i in 0..sel.length() {
                if let Some(item) = sel.item(i) {
                    if let Ok(opt) = item.dyn_into::<web_sys::HtmlOptionElement>() {
                        if let Some(preset) = preset_from_web_value(&opt.value()) {
                            opt.set_text(lang.geometry_preset(preset));
                        }
                    }
                }
            }
        }
    }
    if let Ok(func_val) = js_sys::Reflect::get(&win, &JsValue::from_str("applyGaleCfdWebLang")) {
        if let Ok(func) = func_val.dyn_into::<js_sys::Function>() {
            let _ = func.call1(&win, &JsValue::from_str(lang.code()));
        }
    }
}

#[wasm_bindgen]
pub fn set_lang_from_js(code: &str) {
    if let Some(lang) = Lang::from_locale_str(code) {
        crate::i18n::save_preferred_lang(lang);
        push_event(WebCommand::SetLang(lang));
    }
}

#[wasm_bindgen]
pub fn load_preset_from_js(name: &str) {
    let preset = preset_from_web_value(name).unwrap_or(GeometryPreset::Sphere);
    push_event(WebCommand::SelectPreset(preset));
}

#[wasm_bindgen]
pub fn set_profile_from_js(profile: &str) {
    if let Some(p) = TaskProfile::from_query_str(profile) {
        push_event(WebCommand::SetProfile(p));
    }
}

fn enqueue_url_query_params() {
    let Some(search) = web_sys::window().and_then(|w| w.location().search().ok()) else {
        return;
    };
    let query = search.strip_prefix('?').unwrap_or(&search);
    for pair in query.split('&') {
        let Some((k, v)) = pair.split_once('=') else {
            continue;
        };
        match k.to_ascii_lowercase().as_str() {
            "profile" => {
                if let Some(p) = TaskProfile::from_query_str(v) {
                    push_event(WebCommand::SetProfile(p));
                }
            }
            "modules" => {
                push_event(WebCommand::SetModulesCsv(v.replace("%2C", ",")));
            }
            "lang" => {
                if let Some(l) = Lang::from_locale_str(v) {
                    push_event(WebCommand::SetLang(l));
                }
            }
            "preset" => {
                if let Some(p) = preset_from_web_value(v) {
                    push_event(WebCommand::SelectPreset(p));
                }
            }
            _ => {}
        }
    }
}

pub fn run_wasm() {
    console_error_panic_hook::set_once();
    crate::diagnostics::init_logging();
    set_web_status(true, None);
    install_browser_file_handlers();
    enqueue_url_query_params();

    let Ok(event_loop) = EventLoop::new() else {
        let msg = "Failed to initialize winit web event loop";
        log::error!("{msg}");
        set_web_status(false, Some(msg));
        return;
    };
    event_loop.spawn_app(WasmApp::default());
}

fn read_file_into_queue(file: web_sys::File) {
    let name = file.name();
    let Ok(reader) = web_sys::FileReader::new() else {
        return;
    };
    let reader_cb = reader.clone();
    let onload = Closure::<dyn FnMut(web_sys::ProgressEvent)>::new(move |_| {
        if let Ok(result) = reader_cb.result() {
            let u8_arr = js_sys::Uint8Array::new(&result);
            let bytes = u8_arr.to_vec();
            push_event(WebCommand::LoadMesh {
                name: name.clone(),
                bytes,
            });
        }
    });
    reader.set_onload(Some(onload.as_ref().unchecked_ref()));
    onload.forget();
    let _ = reader.read_as_array_buffer(&file);
}

fn install_browser_file_handlers() {
    let Some(win) = web_sys::window() else {
        return;
    };
    let Some(doc) = win.document() else {
        return;
    };

    let on_win_resize = Closure::<dyn FnMut(web_sys::Event)>::new(move |_| {
        let _ = sync_canvas_backing_size();
    });
    let _ = win.add_event_listener_with_callback("resize", on_win_resize.as_ref().unchecked_ref());
    on_win_resize.forget();

    if let Some(el) = doc.get_element_by_id("stl-upload") {
        let on_change = Closure::<dyn FnMut(web_sys::Event)>::new(move |ev: web_sys::Event| {
            let Some(target) = ev.target() else {
                return;
            };
            let Ok(input) = target.dyn_into::<web_sys::HtmlInputElement>() else {
                return;
            };
            if let Some(files) = input.files() {
                if let Some(file) = files.get(0) {
                    read_file_into_queue(file);
                }
            }
        });
        let _ = el.add_event_listener_with_callback("change", on_change.as_ref().unchecked_ref());
        on_change.forget();
    }

    if let Some(canvas_el) = doc.get_element_by_id("galecfd-canvas") {
        let on_dragover =
            Closure::<dyn FnMut(web_sys::DragEvent)>::new(move |ev: web_sys::DragEvent| {
                ev.prevent_default();
            });
        let _ = canvas_el
            .add_event_listener_with_callback("dragover", on_dragover.as_ref().unchecked_ref());
        on_dragover.forget();

        let on_drop =
            Closure::<dyn FnMut(web_sys::DragEvent)>::new(move |ev: web_sys::DragEvent| {
                ev.prevent_default();
                if let Some(dt) = ev.data_transfer() {
                    if let Some(files) = dt.files() {
                        if let Some(file) = files.get(0) {
                            read_file_into_queue(file);
                        }
                    }
                }
            });
        let _ =
            canvas_el.add_event_listener_with_callback("drop", on_drop.as_ref().unchecked_ref());
        on_drop.forget();
    }
}

type InitPayload = (
    Arc<Window>,
    wgpu::Surface<'static>,
    Result<GpuContext, GpuError>,
);

#[derive(Default)]
struct WasmApp {
    state: Option<RenderState>,
    init_rx: Option<mpsc::Receiver<InitPayload>>,
    init_started: bool,
}

impl WasmApp {
    fn poll_init(&mut self) {
        let Some(rx) = &self.init_rx else {
            return;
        };
        if let Ok((window, surface, res)) = rx.try_recv() {
            self.init_rx = None;
            let size = window.inner_size();
            match res {
                Ok(gpu) => {
                    match RenderState::from_surface_and_gpu(
                        window.clone(),
                        surface,
                        gpu,
                        size.width,
                        size.height,
                    ) {
                        Ok(state) => {
                            self.state = Some(state);
                            set_web_status(false, None);
                            window.request_redraw();
                        }
                        Err(e) => {
                            let msg = format!("RenderState initialization failed: {e}");
                            log::error!("{msg}");
                            set_web_status(false, Some(&msg));
                        }
                    }
                }
                Err(e) => {
                    let msg = format!("WebGPU adapter initialization failed: {e}");
                    log::error!("{msg}");
                    set_web_status(false, Some(&msg));
                }
            }
        }
    }
}

impl ApplicationHandler for WasmApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.init_started {
            return;
        }
        self.init_started = true;

        let canvas = sync_canvas_backing_size();
        let attrs = Window::default_attributes()
            .with_title("GaleCFD WebGPU")
            .with_canvas(canvas);

        let Ok(window) = event_loop.create_window(attrs) else {
            let msg = "Failed to attach winit window to canvas";
            log::error!("{msg}");
            set_web_status(false, Some(msg));
            return;
        };
        let window = Arc::new(window);
        let instance = GpuContext::create_instance();
        let Ok(surface) = instance.create_surface(window.clone()) else {
            let msg = "Failed to create WebGPU canvas surface";
            log::error!("{msg}");
            set_web_status(false, Some(msg));
            return;
        };

        let (tx, rx) = mpsc::channel();
        self.init_rx = Some(rx);
        let wake_window = window.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let gpu_res = GpuContext::from_instance_and_surface(instance, Some(&surface)).await;
            let _ = tx.send((window, surface, gpu_res));
            wake_window.request_redraw();
        });
    }

    fn window_event(&mut self, _event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        self.poll_init();
        if let Some(state) = &mut self.state {
            let _ = state.handle_window_event(&event);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        self.poll_init();
    }
}
