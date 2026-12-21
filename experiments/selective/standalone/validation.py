"""Generate a compact human-facing audit record from the finished run."""

from .build import OUT


def write_report(smoke, release):
    metadata = smoke["summary"]
    rows = smoke["rows"]
    main = {
        k: r
        for k, r in rows.items()
        if k
        not in {*metadata["synthetic_only"], *metadata["templates"], "yv2", "slim1"}
    }
    total = len(rows)
    families = sorted({r["arch"] for r in main.values()})
    if not all(
        r["unchanged"] == (r["input_sha256"] == r["output_sha256"])
        and r["unchanged"] == (r["decision"] == "keep")
        and r["unchanged"] == (r["changed_tensors"] == 0)
        for r in rows.values()
    ):
        raise ValueError("Inconsistent decisions")
    lines = [
        "# Face Cert 離線工具包驗收",
        "",
        (
            "[下載發行包](face-cert-offline.zip) · [使用說明](README.md) · "
            "[逐例紀錄](smoke.json) · [發行摘要](release.json) · "
            "[建置與重現](../../../experiments/selective/standalone/README.md)"
        ),
        "",
        (
            f"主組 {len(families)} 個架構的 {len(main)} 份權重，有 {metadata['main_updates']} 份至少一個方向通過，"
            f"{metadata['main_unchanged']} 份完整保留輸入位元組。"
            "這是原始校正程式與離線包的一致性檢查，沒有計算影像上的 AP 或速度。"
        ),
        "",
        "| 架構 | 權重數 | 有更新 | 原樣保留 | 展開後的更新方向 |",
        "|---|---:|---:|---:|---:|",
    ]
    for family in families:
        sample = [r for r in main.values() if r["arch"] == family]
        kept = sum(r["unchanged"] for r in sample)
        lines.append(
            f"| {family} | {len(sample)} | {len(sample) - kept} | {kept} | "
            f"{sum(r['expanded_axes'] for r in sample)} |"
        )
    lines += [
        "",
        "共用讀出的同一決策可能展開至多個尺度。下列附加案例與主組分開統計。",
        "",
        "| 案例 | 種類 | 展開後的更新方向 | 變更張量數 |",
        "|---|---|---:|---:|",
    ]
    kinds = {
        "yv2": "YOLO-FaceV2 原始權重",
        "slim1": "實際學生權重",
        "full": "全寬結構範本",
        "check": "窄化結構範本",
        "clean": "合成權重，替換 285 個可學張量",
        "synthetic_slim": "合成學生頭",
        "synthetic_v6": "合成 YOLOv6 頭",
        "synthetic_v7": "合成 YOLOv7 頭",
    }
    for k, kind in kinds.items():
        if k in rows:
            r = rows[k]
            lines.append(
                f"| {k} | {kind} | {r['expanded_axes']} | {r['changed_tensors']} |"
            )
    if not metadata["actual_student"]:
        lines += ["", "本份驗收未使用訓練完成的學生權重。"]
    lines += [
        "",
        "## 核對範圍",
        "",
        (
            f"- 共 {total} 個獨立程序，分別從單一 ONNX 和執行檔開始。"
            "每例均拒絕錯誤架構，核對原始程式與離線工具的完整證書和輸出位元組，並拒絕有相鄰證書的重複處理。"
        ),
        (
            f"- 另以關閉一般 site-packages 的 Python 執行 {len(release['minimal']['scenarios'])} 份代表性模型。"
            "只掛載指定的五個相依套件，產生和重新驗證的輸出均吻合。"
        ),
        (
            f"- {release['tests_passed']} 項單元測試全數通過，涵蓋證據篡改、錯誤輸出、解碼常數變更、"
            "外部張量、非有限係數及普通序列化無法保留原始編碼的拒絕案例。"
        ),
        (
            "- 以 CPython 稽核鉤子限制套件外的檔案讀取、網路及子程序事件。"
            "範圍限於 Python 稽核可見的事件，並未實作作業系統層級的隔離。"
        ),
        "",
        "## 可比對的摘要",
        "",
        "| 檔案 | SHA-256 |",
        "|---|---|",
        f"| [face-cert.pyz](face-cert.pyz) | {release['bundle_sha256']} |",
        f"| [face-cert-offline.zip](face-cert-offline.zip) | {release['zip_sha256']} |",
        "",
        (
            "校正是否能改善自然影像上的定位表現，仍須在獨立資料上驗證。"
            "詳見[純權重證書的假設及集合外反例](../cert/README.md)。"
        ),
    ]
    (OUT / "VALIDATION.md").write_text("\n".join(lines) + "\n")
