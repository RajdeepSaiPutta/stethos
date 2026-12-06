#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use tauri::{command, AppHandle};

mod session;
mod sidecar_manager;
use sidecar_manager::SidecarManager;

#[command]
async fn start_sidecar(app: AppHandle) -> Result<String, String> {
    SidecarManager::start(&app).await.map_err(|e| e.to_string())
}

#[command]
async fn stop_sidecar() -> Result<String, String> {
    SidecarManager::stop().await.map_err(|e| e.to_string())
}

#[command]
async fn sidecar_health_check() -> Result<serde_json::Value, String> {
    health_impl().await
}

// the frontend consistently invokes this name; keep it as an alias of
// sidecar_health_check so the two layers can't drift apart silently again
#[command]
async fn python_health_check() -> Result<serde_json::Value, String> {
    health_impl().await
}

async fn health_impl() -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .get("http://127.0.0.1:8765/health")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn run_inference(
    modality: String,
    input_path: String,
    options: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    // Wait for sidecar to be healthy before making the request
    let client = session::client().map_err(|e| e.to_string())?;
    for _ in 0..30 {
        if let Ok(resp) = client.get("http://127.0.0.1:8765/health").send().await {
            if resp.status().is_success() {
                break;
            }
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    }

    let resp = client
        .post("http://127.0.0.1:8765/inference")
        .json(&serde_json::json!({
            "modality": modality,
            "input_path": input_path,
            "options": options.unwrap_or_default(),
        }))
        .timeout(std::time::Duration::from_secs(180))
        .send()
        .await
        .map_err(|e| format!("Failed to connect to sidecar: {}", e))?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn run_inference_data(
    modality: String,
    data: serde_json::Value,
    options: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    // The same as run_inference, but the data travels with the request
    // instead of being read from a file.  The live spirometry session
    // uses this: the measurement is already in the front end and does
    // not have to be written to disk before it can be interpreted.
    let client = session::client().map_err(|e| e.to_string())?;
    for _ in 0..30 {
        if let Ok(resp) = client.get("http://127.0.0.1:8765/health").send().await {
            if resp.status().is_success() {
                break;
            }
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    }

    let resp = client
        .post("http://127.0.0.1:8765/inference")
        .json(&serde_json::json!({
            "modality": modality,
            "input_path": "",
            "data": data,
            "options": options.unwrap_or_default(),
        }))
        .timeout(std::time::Duration::from_secs(180))
        .send()
        .await
        .map_err(|e| format!("Failed to connect to sidecar: {}", e))?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

// ---------------------------------------------------------------------------
// Spirometry devices
// ---------------------------------------------------------------------------

/// The serial ports of this machine, plus the synthetic test signal.
#[command]
async fn spirometry_ports() -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .get("http://127.0.0.1:8765/spirometry/ports")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

/// Check a spirometer before the patient blows into it.
///
/// The sidecar opens the port, reads a few seconds and reports what the
/// device sent: how many lines arrived, how many of them carried a flow
/// and what the lines looked like.  The technician sets the flow column,
/// the unit factor and the baud rate from that, and not from a guess at
/// the bedside.
#[command]
async fn spirometry_probe(
    settings: serde_json::Value,
    seconds: Option<f64>,
) -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let mut payload = settings;
    if let Some(seconds) = seconds {
        if let Some(object) = payload.as_object_mut() {
            object.insert("seconds".to_string(), serde_json::json!(seconds));
        }
    }
    let resp = client
        .post("http://127.0.0.1:8765/spirometry/probe")
        .json(&payload)
        .timeout(std::time::Duration::from_secs(30))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    if let Some(detail) = json.get("detail").and_then(|value| value.as_str()) {
        return Err(detail.to_string());
    }
    Ok(json)
}

/// Start reading a spirometer.
#[command]
async fn spirometry_start(settings: serde_json::Value) -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .post("http://127.0.0.1:8765/spirometry/start")
        .json(&settings)
        .timeout(std::time::Duration::from_secs(15))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

/// Read the samples of the running capture and hand them to the window.
///
/// The sidecar streams the samples over server-sent events; this command
/// forwards them as Tauri events, which the window always receives - a
/// webview cannot be relied on to open a cross-origin event stream of
/// its own.
#[command]
async fn spirometry_stream(app: AppHandle) -> Result<(), String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let mut response = client
        .get("http://127.0.0.1:8765/spirometry/stream")
        .send()
        .await
        .map_err(|e| format!("Failed to connect to sidecar: {}", e))?;

    tauri::async_runtime::spawn(async move {
        use tauri::Emitter;
        let mut buffer = String::new();
        loop {
            let chunk = match response.chunk().await {
                Ok(Some(chunk)) => chunk,
                Ok(None) => break,
                Err(error) => {
                    let _ = app.emit(
                        "spirometry-error",
                        format!("the capture stream failed: {}", error),
                    );
                    break;
                }
            };
            buffer.push_str(&String::from_utf8_lossy(&chunk));

            // The sidecar sends one event per line: "data: {...}\n\n".
            while let Some(position) = buffer.find("\n\n") {
                let block: String = buffer.drain(..position + 2).collect();
                for line in block.lines() {
                    let Some(payload) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let trimmed = payload.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<serde_json::Value>(trimmed) {
                        Ok(value) => {
                            let _ = app.emit("spirometry-sample", value);
                        }
                        Err(error) => {
                            tracing::warn!("unreadable sample from the sidecar: {}", error);
                        }
                    }
                }
            }
        }
        let _ = app.emit("spirometry-ended", ());
    });

    Ok(())
}

/// Stop reading the spirometer.
#[command]
async fn spirometry_stop() -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .post("http://127.0.0.1:8765/spirometry/stop")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn run_fusion_inference(
    inputs: serde_json::Value,
) -> Result<serde_json::Value, String> {
    // Wait for sidecar to be healthy before making the request
    let client = session::client().map_err(|e| e.to_string())?;
    for _ in 0..30 {
        if let Ok(resp) = client.get("http://127.0.0.1:8765/health").send().await {
            if resp.status().is_success() {
                break;
            }
        }
        tokio::time::sleep(tokio::time::Duration::from_millis(500)).await;
    }

    let resp = client
        .post("http://127.0.0.1:8765/fusion")
        .json(&inputs)
        .timeout(std::time::Duration::from_secs(180))
        .send()
        .await
        .map_err(|e| format!("Failed to connect to sidecar: {}", e))?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn export_report(
    format: String,
    data: serde_json::Value,
    output_path: String,
    operator: Option<String>,
) -> Result<String, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let mut request = client
        .post("http://127.0.0.1:8765/export")
        .json(&serde_json::json!({
            "format": format,
            "data": data,
            "output_path": output_path
        }))
        .timeout(std::time::Duration::from_secs(60));
    // The export carries the data of a patient out of the app, so it
    // asks for the operator the same way every other write of patient
    // data does.
    if let Some(token) = operator.filter(|value| !value.is_empty()) {
        request = request.header("x-stethos-operator", token);
    }
    let resp = request.send().await.map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json.get("path").and_then(|v| v.as_str()).unwrap_or("").to_string())
}

/// Download a file from the sidecar and write it to a path.
///
/// The exports of a patient come back as a PDF, a CSV or a ZIP.  The
/// answer of the sidecar is therefore binary, and the webview has no
/// download manager: the shell does the download and writes the file
/// the user picked.
///
/// The path is checked, so a caller cannot use the sidecar as a way
/// into the machine.
#[command]
async fn sidecar_download(
    path: String,
    destination: String,
    operator: Option<String>,
) -> Result<String, String> {
    if !path.starts_with('/') || path.contains("..") {
        return Err(format!("refusing the path {path}"));
    }
    let url = format!("http://127.0.0.1:8765{path}");
    let client = session::client().map_err(|e| e.to_string())?;
    let mut request = client
        .post(&url)
        .timeout(std::time::Duration::from_secs(120));
    if let Some(token) = operator.filter(|value| !value.is_empty()) {
        request = request.header("x-stethos-operator", token);
    }
    let resp = request.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    if !status.is_success() {
        let text = resp.text().await.unwrap_or_default();
        return Err(format!("the sidecar answered {status}: {text}"));
    }
    let bytes = resp.bytes().await.map_err(|e| e.to_string())?;
    std::fs::write(&destination, &bytes)
        .map_err(|e| format!("the file was not written: {e}"))?;
    Ok(destination)
}

#[command]
async fn list_models() -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .get("http://127.0.0.1:8765/models")
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn set_device(device: String) -> Result<serde_json::Value, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .post("http://127.0.0.1:8765/device")
        .json(&serde_json::json!({ "device": device }))
        .timeout(std::time::Duration::from_secs(120))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json)
}

#[command]
async fn download_model(model_name: String) -> Result<String, String> {
    let client = session::client().map_err(|e| e.to_string())?;
    let resp = client
        .post("http://127.0.0.1:8765/models/download")
        .json(&serde_json::json!({ "model": model_name }))
        .timeout(std::time::Duration::from_secs(600))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let json: serde_json::Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(json.get("message").and_then(|v| v.as_str()).unwrap_or("Done").to_string())
}

/// Call any endpoint of the sidecar.
///
/// The patient record store lives in the sidecar, and a Rust command for
/// every endpoint of it would be a lot of Rust for a lot of JSON. The
/// address is the loopback and nothing else: the path is checked, so a
/// caller cannot use the sidecar as a way into the machine.
///
/// The operator session travels with the request when the interface has
/// one. A locked workstation refuses every write of patient data, and
/// the sidecar is the one that refuses it.
#[command]
async fn sidecar_request(
    method: String,
    path: String,
    body: Option<serde_json::Value>,
    operator: Option<String>,
) -> Result<serde_json::Value, String> {
    if !path.starts_with('/') || path.contains("..") {
        return Err(format!("refusing the path {path}"));
    }
    let method = reqwest::Method::from_bytes(method.as_bytes())
        .map_err(|_| format!("{method} is not a method"))?;
    let url = format!("http://127.0.0.1:8765{path}");
    let client = session::client().map_err(|e| e.to_string())?;
    let mut request = client
        .request(method, &url)
        .timeout(std::time::Duration::from_secs(60));
    if let Some(token) = operator.filter(|value| !value.is_empty()) {
        request = request.header("x-stethos-operator", token);
    }
    if let Some(body) = body {
        request = request.json(&body);
    }
    let resp = request.send().await.map_err(|e| e.to_string())?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("the sidecar answered {status}: {text}"));
    }
    serde_json::from_str(&text).map_err(|e| e.to_string())
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    // Wayland sessions can kill the webkit webview with a Gdk protocol error
    // before the window ever paints. XWayland is present on every Linux
    // desktop that ships Wayland, so route the app through it.
    #[cfg(target_os = "linux")]
    {
        if std::env::var_os("GDK_BACKEND").is_none() {
            std::env::set_var("GDK_BACKEND", "x11");
        }
        if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
            std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
        }
    }

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_fs::init())
        .plugin(tauri_plugin_opener::init())
        // page-load logging at error level so it passes any RUST_LOG filter —
        // this is how we diagnose webview blankness/error pages for good
        .on_page_load(|webview, payload| {
            tracing::error!(
                "page load: url={} event={:?}",
                payload.url(),
                payload.event()
            );
            let _ = webview;
        })
        .invoke_handler(tauri::generate_handler![
            start_sidecar,
            stop_sidecar,
            sidecar_health_check,
            python_health_check,
            run_inference,
            run_inference_data,
            run_fusion_inference,
            export_report,
            list_models,
            set_device,
            download_model,
            spirometry_ports,
            spirometry_probe,
            spirometry_start,
            spirometry_stream,
            spirometry_stop,
            sidecar_request,
            sidecar_download
        ])
        .setup(|app| {
            let handle = app.handle().clone();

            // The session token comes before the sidecar: the sidecar
            // is started with it and every request carries it.
            if let Err(error) = session::init(&handle) {
                tracing::error!("the session token is not ready: {}", error);
                return Err(error.into());
            }

            tauri::async_runtime::spawn(async move {
                tracing::info!("Setup hook: starting sidecar...");
                if let Err(e) = SidecarManager::start(&handle).await {
                    tracing::error!("Failed to start sidecar: {}", e);
                } else {
                    tracing::info!("Sidecar started successfully");
                }
            });
            Ok(())
        })
        .on_window_event(|_window, event| {
            if let tauri::WindowEvent::CloseRequested { .. } = event {
                tauri::async_runtime::block_on(async {
                    let _ = SidecarManager::stop().await;
                });
            }
        })
        .build(tauri::generate_context!())
        .expect("error while building the tauri application")
        .run(|_app, event| {
            // The window may be closed by the window manager, the shell
            // may be killed, and the last exit is the one that leaves a
            // sidecar behind.  The sidecar watches for its parent as
            // well, but it should not wait to be told.
            if let tauri::RunEvent::Exit = event {
                tauri::async_runtime::block_on(async {
                    let _ = SidecarManager::stop().await;
                });
            }
        });
}