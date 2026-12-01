//! Browser WebGPU/WASM entry point (`wasm32-unknown-unknown`) built with Trunk.

use crate::ui::RenderState;
use aero_core::GpuContext;
use aero_geo::GeometryPreset;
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
}

static PENDING_EVENTS: Mutex<Vec<WebCommand>> = Mutex::new(Vec::new());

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

pub(crate) fn trigger_file_input() {
    if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
        if let Some(el) = doc.get_element_by_id("stl-upload") {
            if let Ok(input) = el.dyn_into::<web_sys::HtmlInputElement>() {
                input.click();
            }
        }
    }
}

pub(crate) fn download_csv(csv_text: &str) {
    let Some(win) = web_sys::window() else {
        return;
    };
    let Some(doc) = win.document() else {
        return;
    };
    let parts = js_sys::Array::new();
    parts.push(&JsValue::from_str(csv_text));
    let opts = web_sys::BlobPropertyBag::new();
    opts.set_type("text/csv;charset=utf-8;");
    let Ok(blob) = web_sys::Blob::new_with_str_sequence_and_options(&parts, &opts) else {
        return;
    };
    let Ok(url) = web_sys::Url::create_object_url_with_blob(&blob) else {
        return;
    };
    if let Ok(el) = doc.create_element("a") {
        if let Ok(a) = el.dyn_into::<web_sys::HtmlAnchorElement>() {
            a.set_href(&url);
            a.set_download("galecfd_telemetry.csv");
            a.click();
        }
    }
    let _ = web_sys::Url::revoke_object_url(&url);
}

#[wasm_bindgen]
pub fn load_preset_from_js(name: &str) {
    let preset = match name {
        "naca0012" => GeometryPreset::Naca0012,
        "naca2412" => GeometryPreset::Naca2412,
        "naca4412" => GeometryPreset::Naca4412,
        "slotted-flap" => GeometryPreset::SlottedFlap,
        "sc2-0714" | "supercritical-sc20714" => GeometryPreset::SupercriticalSc20714,
        "e387" | "eppler-e387" => GeometryPreset::EpplerE387,
        "fpv-wing" => GeometryPreset::FpvWing,
        "cooling-duct" => GeometryPreset::CoolingDuct,
        "printer-duct-5015" => GeometryPreset::PrinterDuct5015,
        "server-chassis-2u" => GeometryPreset::ServerChassis2U,
        "cylinder" => GeometryPreset::Cylinder,
        "ahmed25" => GeometryPreset::Ahmed25,
        "ahmed25-stilts" => GeometryPreset::Ahmed25Stilts,
        "ahmed35-stilts" => GeometryPreset::Ahmed35Stilts,
        "cube" => GeometryPreset::Cube,
        "flat-plate" | "flat-plate90" => GeometryPreset::FlatPlate90,
        _ => GeometryPreset::Sphere,
    };
    push_event(WebCommand::SelectPreset(preset));
}

pub fn run_wasm() {
    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);

    install_browser_file_handlers();

    let Ok(event_loop) = EventLoop::new() else {
        log::error!("Failed to initialize winit web event loop");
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
    let Some(doc) = web_sys::window().and_then(|w| w.document()) else {
        return;
    };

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
    Result<GpuContext, aero_core::GpuError>,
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
                            window.request_redraw();
                        }
                        Err(e) => {
                            log::error!("RenderState initialization failed: {e}");
                        }
                    }
                }
                Err(e) => {
                    log::error!("WebGPU adapter initialization failed: {e}");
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

        let canvas = web_sys::window()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("galecfd-canvas"))
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok());

        let attrs = Window::default_attributes()
            .with_title("GaleCFD WebGPU")
            .with_canvas(canvas);

        let Ok(window) = event_loop.create_window(attrs) else {
            log::error!("Failed to attach winit window to canvas");
            return;
        };
        let window = Arc::new(window);
        let instance = GpuContext::create_instance();
        let Ok(surface) = instance.create_surface(window.clone()) else {
            log::error!("Failed to create WebGPU surface");
            return;
        };

        let (tx, rx) = mpsc::channel();
        self.init_rx = Some(rx);
        wasm_bindgen_futures::spawn_local(async move {
            let gpu_res = GpuContext::from_instance_and_surface(instance, Some(&surface)).await;
            let _ = tx.send((window, surface, gpu_res));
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
        if let Some(state) = &mut self.state {
            state.render();
        }
    }
}
