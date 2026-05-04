"""Capture screenshots of a running local application (development tool).

Start the app with `uv run transaction-risk demo`, then run
`uv run python scripts/capture_screenshot.py`. Uses an installed Edge or Chrome.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8501")
    parser.add_argument("--channel", default="msedge", choices=("msedge", "chrome"))
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1300})
        page.goto(args.url)
        page.get_by_role("tab", name="Replay").wait_for(timeout=90_000)
        for tab, name, ready in (
            ("Replay", "replay.png", "Current parties, previous 7 days"),
            ("Investigation", "investigation.png", "Account relationships"),
            ("Experiments", "experiments.png", "Precision and recall"),
        ):
            page.get_by_role("tab", name=tab).click()
            page.get_by_text(ready).wait_for(timeout=60_000)
            page.locator(".js-plotly-plot:visible").first.wait_for(timeout=60_000)
            page.wait_for_timeout(2500)
            page.screenshot(path=str(args.out / name))
            print(f"wrote {args.out / name}")
        browser.close()


if __name__ == "__main__":
    main()
