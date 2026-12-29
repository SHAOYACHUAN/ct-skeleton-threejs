"""End-to-end browser test: upload a NIfTI and open the new 3D case."""
from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path("data/dl/upload_ui")
OUT.mkdir(parents=True, exist_ok=True)
SAMPLE = Path("data/dl/upload_sample_chest.nii.gz")

with sync_playwright() as p:
    browser = p.chromium.launch(
        channel="msedge", headless=True,
        args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"],
    )
    page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
    logs: list[str] = []
    page.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"[pageerror] {e}"))
    page.goto("http://127.0.0.1:8090/", wait_until="domcontentloaded")
    page.wait_for_selector("body[data-ready='1']", timeout=240_000)
    page.wait_for_timeout(1000)
    page.click("#btn-upload")
    page.wait_for_selector("#upload-modal:not([hidden])", timeout=10_000)
    page.set_input_files("#upload-file", str(SAMPLE))
    page.click("#upload-start")
    page.wait_for_timeout(3000)
    print("AFTER_UPLOAD_START", page.inner_text("#upload-status"))
    page.wait_for_selector("#upload-open:not([hidden])", timeout=1_200_000)
    page.wait_for_timeout(500)
    href = page.get_attribute("#upload-open", "href")
    print("DONE href", href, "status", page.inner_text("#upload-status"))
    page.screenshot(path=str(OUT / "upload_completed.png"))
    page.close()

    case_page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
    case_errors: list[str] = []
    case_page.on("pageerror", lambda e: case_errors.append(str(e)))
    case_page.goto("http://127.0.0.1:8090/" + href.lstrip("./"), wait_until="domcontentloaded", timeout=120_000)
    case_page.wait_for_selector("body[data-ready='1']", timeout=240_000)
    case_page.wait_for_timeout(1500)
    info = case_page.evaluate(
        "() => ({kicker:document.querySelector('#brand-kicker').textContent,"
        " tris:document.querySelector('#info-tris').textContent,"
        " native:document.querySelector('#info-native').textContent,"
        " source:window.__APP__.state.meta.display.source,"
        " nz:window.__APP__.state.nz,"
        " volume:window.__APP__.state.meta.volume.dims})"
    )
    print("NEW_CASE", info, "pageerrors", case_errors)
    case_page.screenshot(path=str(OUT / "uploaded_case_final.png"))
    print("---- console errors/warnings ----")
    for line in logs:
        if "[error]" in line or "[pageerror]" in line or "GL_INVALID" in line:
            print(line)
    browser.close()
