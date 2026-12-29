"""Headless screenshot / smoke test of the Three.js app (uses system Edge).

    python scripts/screenshot.py [url]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8090/"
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

        page.wait_for_selector("body[data-ready='1']", timeout=180_000)
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "01_skeleton.png"))
        print("skeleton screenshot; info:", page.evaluate(
            "() => ({mode: window.__APP__.ui.mode, webgl2: window.__APP__.renderer.capabilities.isWebGL2,"
            " tris: window.__APP__.state.meta.skeleton && window.__APP__.state.meta.skeleton.triangles,"
            " slices: window.__APP__.state.nz})"
        ))

        # axial CT plane cutting the skeleton (also lifts the camera a little)
        page.evaluate(
            "() => { const el = document.querySelector('#toggle-sliceplane');"
            " el.checked = true; el.dispatchEvent(new Event('change', { bubbles: true })); }"
        )
        page.wait_for_timeout(1500)
        page.screenshot(path=str(OUT / "04_sliceplane.png"))
        page.evaluate(
            "() => { const el = document.querySelector('#toggle-sliceplane');"
            " el.checked = false; el.dispatchEvent(new Event('change', { bubbles: true })); }"
        )
        print("slice-plane screenshot")

        # stack mode
        page.click(".mode[data-mode='stack']")
        page.wait_for_timeout(2500)
        page.screenshot(path=str(OUT / "02_stack.png"))
        print("stack screenshot")

        # volume mode
        page.click(".mode[data-mode='volume']")
        page.wait_for_timeout(6000)
        page.screenshot(path=str(OUT / "03_volume.png"))
        print("volume screenshot; fps:", page.inner_text("#fps"))

        print("---- console ----")
        for line in logs:
            print(line)
        browser.close()


if __name__ == "__main__":
    main()
