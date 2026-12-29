"""Smoke test for the input/reconstruction comparison window."""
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
    page.goto("http://127.0.0.1:8090/?v=compare", wait_until="domcontentloaded")
    page.wait_for_selector("body[data-ready='1']", timeout=240_000)
    page.wait_for_timeout(1500)

    page.click("#btn-compare")
    page.wait_for_function("() => !document.querySelector('#compare-modal').hidden", timeout=10_000)
    page.wait_for_function(
        "() => (document.querySelector('#compare-right-note')?.textContent || '').includes('同层')",
        timeout=240_000,
    )
    page.wait_for_timeout(600)
    page.screenshot(path=str(OUT / "11_compare_window.png"))

    page.evaluate(
        "() => { const el=document.querySelector('#compare-range'); el.value='600';"
        " el.dispatchEvent(new Event('input',{bubbles:true})); }"
    )
    page.wait_for_timeout(700)
    page.screenshot(path=str(OUT / "12_compare_window_600.png"))

    info = page.evaluate(
        "() => { const L=document.querySelector('#compare-left').getContext('2d');"
        " const R=document.querySelector('#compare-right').getContext('2d');"
        " const ld=L.getImageData(0,0,320,320).data; const rd=R.getImageData(0,0,320,320).data;"
        " let ls=0, rs=0; for (let i=0;i<ld.length;i+=4){ls+=ld[i]; rs+=rd[i];}"
        " return {modalHidden: document.querySelector('#compare-modal').hidden,"
        " compareOpen: window.__APP__.state.compareOpen, slice: window.__APP__.ui.slice,"
        " maskBytes: window.__APP__.state.boneMaskData?.length || 0,"
        " leftBrightness: ls, rightBrightness: rs,"
        " leftNote: document.querySelector('#compare-left-note').textContent,"
        " rightNote: document.querySelector('#compare-right-note').textContent,"
        " loadingHidden: document.querySelector('#compare-loading').hidden}; }"
    )
    print("INFO", info)
    page.click("#compare-close")
    page.wait_for_timeout(300)
    closed = page.evaluate("() => ({hidden: document.querySelector('#compare-modal').hidden, open: window.__APP__.state.compareOpen})")
    print("CLOSED", closed)
    print("---- console errors/warnings ----")
    for line in logs:
        if "[error]" in line or "[pageerror]" in line or "GL_INVALID" in line:
            print(line)
    browser.close()
