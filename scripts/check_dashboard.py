"""Verify five dashboard routes and capture screenshots using a local browser."""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import Page, expect, sync_playwright


def screenshot(page: Page, destination: Path, name: str) -> None:
    expect(page.get_by_test_id("stException")).to_have_count(0)
    page.screenshot(path=destination / f"{name}.png", animations="disabled")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8767")
    parser.add_argument("--channel", default="msedge")
    parser.add_argument("--destination", type=Path, default=Path("docs/screenshots"))
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel, headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        page.goto(args.url, wait_until="domcontentloaded")
        expect(page.get_by_role("heading", name="ARC Reasoning Lab", exact=True)).to_be_visible(
            timeout=30000
        )
        for view, heading, expected, image in (
            ("Overview", "ARC Reasoning Lab", "Follow the data flow", "overview"),
            ("Task explorer", "Task explorer", "Candidates examined", "task-explorer"),
            (
                "Environment explorer",
                "Environment explorer",
                "Action timeline",
                "environment-explorer",
            ),
            ("Experiments", "Experiment comparison", "Runtime distribution", "experiments"),
            ("Methodology", "Research methodology", "Static task search", None),
        ):
            if view != "Overview":
                page.get_by_test_id("stSidebar").get_by_text(view, exact=True).click()
            expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible(
                timeout=30000
            )
            expect(page.get_by_text(expected, exact=True).first).to_be_visible(timeout=30000)
            if view in {"Task explorer", "Environment explorer", "Experiments"}:
                expect(
                    page.get_by_test_id("stPlotlyChart").first.locator(".main-svg").first
                ).to_be_visible()
            if view == "Environment explorer":
                page.get_by_role("slider").press("ArrowRight")
                expect(page.get_by_text("probe unknown action", exact=True)).to_be_visible()
            if image:
                screenshot(page, args.destination, image)
            expect(page.get_by_test_id("stException")).to_have_count(0)
            print(f"PASS {view}")
        browser.close()


if __name__ == "__main__":
    main()
