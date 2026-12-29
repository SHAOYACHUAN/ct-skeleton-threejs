"""Playwright smoke test for AI bone-mask volume rendering."""
from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8090/"
OUT = Path("data/shots")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(
            channel="msedge",
            headless=True,
            args=[
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--ignore-gpu-blocklist",
                "--enable-webgl",
            ],
        )
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        logs: list[str] = []
        page.on("console", lambda m: logs.append(f"[{m.type}] {m.text}"))
        page.on("pageerror", lambda e: logs.append(f"[pageerror] {e}"))
        page.goto(URL, wait_until="domcontentloaded")
        page.wait_for_selector("body[data-ready='1']", timeout=240_000)
        page.wait_for_timeout(2500)

        page.click(".mode[data-mode='volume']")
        page.wait_for_timeout(6000)
        page.screenshot(path=str(OUT / "06_volume_260.png"))

        page.evaluate(
            "() => { const el = document.querySelector('#range-threshold');"
            " el.value = '120'; el.dispatchEvent(new Event('input', { bubbles: true })); }"
        )
        page.wait_for_timeout(3500)
        page.screenshot(path=str(OUT / "07_volume_120_raw.png"))

        page.evaluate(
            "() => { const el = document.querySelector('#toggle-aimask');"
            " el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true })); }"
        )
        page.wait_for_function(
            "() => (document.querySelector('#aimask-state')?.textContent || '').includes('已启用')",
            timeout=240_000,
        )
        page.wait_for_timeout(4500)
        page.screenshot(path=str(OUT / "08_volume_ai_mask.png"))

        info = page.evaluate(
            "() => ({mode: window.__APP__.ui.mode,"
            " threshold: window.__APP__.ui.volumeMode.threshold,"
            " boneMask: window.__APP__.ui.volumeMode.boneMask,"
            " hasMaskTex: !!window.__APP__.state.boneMaskTex,"
            " useMask: window.__APP__.state.volumeMat?.uniforms.uUseMask.value,"
            " maskDims: window.__APP__.state.boneMaskTex ?"
            " [window.__APP__.state.boneMaskTex.image.width, window.__APP__.state.boneMaskTex.image.height, window.__APP__.state.boneMaskTex.image.depth] : null,"
            " stateText: document.querySelector('#aimask-state')?.textContent,"
            " thresholdOut: document.querySelector('#out-threshold')?.textContent,"
            " fps: document.querySelector('#fps')?.textContent})"
        )
        print("INFO", info)
        print("---- console ----")
        for line in logs:
            print(line)
        browser.close()


if __name__ == "__main__":
    main()
