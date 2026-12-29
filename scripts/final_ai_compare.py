"""Final validation: abdomen close-up raw 120 HU vs AI mask, plus toggle restore."""
from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path("data/shots")
OUT.mkdir(parents=True, exist_ok=True)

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
    page.wait_for_timeout(1500)
    page.click(".mode[data-mode='volume']")
    page.wait_for_timeout(5000)

    # raw 120 HU + soft ghost off, zoom into abdomen/pelvis
    page.evaluate(
        "() => { const s=document.querySelector('#range-threshold'); s.value='120';"
        " s.dispatchEvent(new Event('input',{bubbles:true}));"
        " const soft=document.querySelector('#toggle-soft'); soft.checked=false;"
        " soft.dispatchEvent(new Event('change',{bubbles:true}));"
        " const A=window.__APP__; A.controls.target.set(0,180,0); A.camera.position.set(100,320,1000);"
        " A.controls.update(); }"
    )
    page.wait_for_timeout(3500)
    page.screenshot(path=str(OUT / "09_abdomen_raw120.png"))

    page.evaluate(
        "() => { const el=document.querySelector('#toggle-aimask'); el.checked=true;"
        " el.dispatchEvent(new Event('change',{bubbles:true})); }"
    )
    page.wait_for_function(
        "() => (document.querySelector('#aimask-state')?.textContent || '').includes('已启用')", timeout=240_000
    )
    page.wait_for_timeout(4000)
    page.screenshot(path=str(OUT / "10_abdomen_ai_mask.png"))

    page.evaluate(
        "() => { const el=document.querySelector('#toggle-aimask'); el.checked=false;"
        " el.dispatchEvent(new Event('change',{bubbles:true})); }"
    )
    page.wait_for_timeout(1500)
    restored = page.evaluate(
        "() => ({threshold: window.__APP__.ui.volumeMode.threshold,"
        " soft: window.__APP__.ui.volumeMode.soft,"
        " boneMask: window.__APP__.ui.volumeMode.boneMask,"
        " useMask: window.__APP__.state.volumeMat?.uniforms.uUseMask.value,"
        " softBox: document.querySelector('#toggle-soft')?.checked})"
    )
    print("RESTORED", restored)
    print("---- console errors/warnings ----")
    for line in logs:
        if "[error]" in line or "[pageerror]" in line or "GL_INVALID" in line:
            print(line)
    browser.close()
