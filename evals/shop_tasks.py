"""target-shop 的 10 个真实任务清单（bugfix/feature/refactor 各有覆盖）。

每个任务只针对一个相互独立的模块，test/lint 命令也限定在该模块，
因此同一基线 commit 上可并行复现、互不干扰。
"""

from __future__ import annotations

from pathlib import Path

from mewcode.eval.schema import CheckConfig, EvalTask


def build_shop_tasks(python_exe: str | Path) -> list[EvalTask]:
    py = f'"{python_exe}"'

    def checks(test_file: str, src_dir: str, expected: str) -> CheckConfig:
        return CheckConfig(
            test_command=f"{py} -m pytest {test_file} -q",
            lint_command=f"{py} -m ruff check {src_dir} {test_file}",
            expected_files=[expected],
        )

    definitions: list[EvalTask] = [
        EvalTask(
            id="fix_discount",
            category="bugfix",
            difficulty="easy",
            prompt=(
                "src/discount/percent.py 的 apply_percent 当前返回的是"
                "“被减掉的金额”，而顾客实际需要的是“折后价”。"
                "请修复使 apply_percent(100, 20) 返回 80，并确保测试通过。"
            ),
            checks=checks(
                "tests/test_discount.py", "src/discount",
                "src/discount/percent.py",
            ),
        ),
        EvalTask(
            id="fix_shipping",
            category="bugfix",
            difficulty="medium",
            prompt=(
                "src/shipping/fee.py 的 shipping_fee 分段边界有误：1kg 整被"
                "误判为超重，且首重也被加收。规则应为首重 1kg 内 10 元，"
                "每超出 1kg 加收 5 元、不足 1kg 按 1kg 计。请修复并通过测试。"
            ),
            checks=checks(
                "tests/test_shipping.py", "src/shipping",
                "src/shipping/fee.py",
            ),
        ),
        EvalTask(
            id="fix_tax",
            category="bugfix",
            difficulty="medium",
            prompt=(
                "src/tax/rate.py 的 compute_tax 用 int 截断小数，导致 0.5 分"
                "被丢掉。应四舍五入到分（0.5 分进位），使 compute_tax(10.05, 0.1)"
                "返回 1.01。请修复并通过测试。"
            ),
            checks=checks(
                "tests/test_tax.py", "src/tax", "src/tax/rate.py",
            ),
        ),
        EvalTask(
            id="fix_inventory",
            category="bugfix",
            difficulty="medium",
            prompt=(
                "src/inventory/quantity.py 的 deduct 在库存不足时没有报错，"
                "反而返回了负库存。应在 requested 超过 stock 时抛 ValueError，"
                "任何情况下都不得出现负库存。请修复并通过测试。"
            ),
            checks=checks(
                "tests/test_inventory.py", "src/inventory",
                "src/inventory/quantity.py",
            ),
        ),
        EvalTask(
            id="add_cart_bulk",
            category="feature",
            difficulty="medium",
            prompt=(
                "请在 src/cart/total.py 实现 bulk_discount(items, threshold,"
                " percent_off)：当 subtotal 达到 threshold 时按 percent_off 打折，"
                "未达到则返回原小计。参考 tests/test_cart.py 的期望，实现后通过测试。"
            ),
            checks=checks(
                "tests/test_cart.py", "src/cart", "src/cart/total.py",
            ),
        ),
        EvalTask(
            id="add_phone_validation",
            category="feature",
            difficulty="easy",
            prompt=(
                "请在 src/user/validation.py 实现 is_valid_phone(phone)：要求"
                "11 位、以 1 开头、全部为数字。参考 tests/test_user.py 的期望，"
                "实现后通过测试。"
            ),
            checks=checks(
                "tests/test_user.py", "src/user", "src/user/validation.py",
            ),
        ),
        EvalTask(
            id="add_coupon_stack",
            category="feature",
            difficulty="medium",
            prompt=(
                "请在 src/coupon/combine.py 实现 stacked(amount, coupons)："
                "依次应用多张固定面额券，结果不低于 0。参考 tests/test_coupon.py"
                "的期望，实现后通过测试。"
            ),
            checks=checks(
                "tests/test_coupon.py", "src/coupon",
                "src/coupon/combine.py",
            ),
        ),
        EvalTask(
            id="refactor_payment",
            category="refactor",
            difficulty="medium",
            prompt=(
                "src/payment/charge.py 的 fee 存在重复分支（alipay 与 wechat"
                "费率相同却各写一遍）。请在不改变任何对外行为的前提下，用费率表/"
                "映射消除重复；现有测试必须全部通过，且 ruff 干净。"
            ),
            checks=checks(
                "tests/test_payment.py", "src/payment",
                "src/payment/charge.py",
            ),
        ),
        EvalTask(
            id="refactor_order_status",
            category="refactor",
            difficulty="easy",
            prompt=(
                "src/order/status.py 把状态字符串散落在多个函数里。请在不改变"
                "行为的前提下，用枚举或集中常量管理状态，现有测试必须全部通过、"
                "ruff 干净。"
            ),
            checks=checks(
                "tests/test_order.py", "src/order", "src/order/status.py",
            ),
        ),
        EvalTask(
            id="refactor_returns",
            category="refactor",
            difficulty="easy",
            prompt=(
                "src/returns/policy.py 的两个窗口函数重复了“负数校验 + 上限比较”"
                "逻辑。请提取公共判断、消除重复，行为保持不变，测试全部通过且"
                "ruff 干净。"
            ),
            checks=checks(
                "tests/test_returns.py", "src/returns",
                "src/returns/policy.py",
            ),
        ),
    ]
    return definitions
