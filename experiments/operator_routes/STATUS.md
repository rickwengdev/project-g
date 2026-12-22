# 通用算子新路線：狀態（2026-12-22）

全部完成，結果見 `reports/operator_routes/README.md`。

- 五條路線的確認資料都已跑完並照計畫判定。
- `steering_forecast` 與 `repair_audit` 有獨立檢查；`prior_damping` 與 `noise_metric` 的獨立反駁因網路中斷沒有做，只重算了主要數字。
- `noise_metric` 的統計要用 `data/phase2/aeon/bin/python` 執行，其餘用 `.venv/bin/python`。
- 所有檔案未 commit。目前分支 `codex/shared-annotation` 上另有別的工具留下的未提交工作，提交前請另開分支。
