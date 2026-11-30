"""Browser checks used by the optional native-stack UI test (Playwright and Edge)."""

import os

from playwright.sync_api import expect, sync_playwright


def enter(page, token):
    page.goto(os.environ["WORKBENCH_URL"] + "/returns")
    page.locator("#credential").fill(token)
    page.get_by_role("button", name="进入工作台").click()
    expect(page.locator("#desk")).to_be_visible()


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        buyer = browser.new_page()
        enter(buyer, os.environ["WORKBENCH_BUYER"])
        buyer.locator("#order").fill("3000006")
        buyer.locator("#prepare button").click()
        expect(buyer.locator("#detail")).to_contain_text("申请追踪号")
        buyer.get_by_role("button", name="查看工具执行轨迹").click()
        expect(buyer.locator("#detail")).to_contain_text("draft → prepared")
        buyer.get_by_role("button", name="确认提交申请").click()
        expect(buyer.locator("#detail strong")).to_contain_text("待人工审核")
        staff = browser.new_page()
        enter(staff, os.environ["WORKBENCH_STAFF"])
        staff.locator("#cases").get_by_role("button", name="3000006 · 待人工审核").click()
        staff.locator("#detail").get_by_role("button", name="审核通过", exact=True).click()
        expect(staff.locator("#detail strong")).to_contain_text("3000006 · 审核通过")
        staff.locator("#salesForm button").click()
        expect(staff.locator("#salesResult")).to_contain_text("依据订单")
        buyer.locator("#refresh").click()
        expect(buyer.locator("#detail strong")).to_contain_text("审核通过")
        browser.close()


if __name__ == "__main__":
    main()
