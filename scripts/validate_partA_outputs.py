from pathlib import Path

import pandas as pd

from src.validation import validate_orders


DATASETS = {
    "train.csv": False,
    "test.csv": False,
    "train_imputed.csv": True,
    "test_imputed.csv": True,
}


def main():
    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)

    report_lines = [
        "# Part A - Data Validation Report",
        "",
        "| Dataset | Rows | Missing values in imputation columns | Status |",
        "|---|---:|---:|---|",
    ]

    failed = False

    for filename, require_imputed in DATASETS.items():
        path = Path("data") / filename

        if not path.exists():
            print(f"FAIL: {path} does not exist")
            report_lines.append(
                f"| {filename} | - | - | FAIL: file missing |"
            )
            failed = True
            continue

        df = pd.read_csv(path)

        issues = validate_orders(
            df,
            filename,
            require_imputed=require_imputed,
        )

        missing_count = (
            df[["distance_km", "prep_time_min", "rider_load", "weather"]]
            .isna()
            .sum()
            .sum()
        )

        status = "PASS" if not issues else "FAIL"

        print(f"\n{filename}: {status}")
        print(f"Rows: {len(df)}")
        print(f"Missing values in monitored columns: {missing_count}")

        for issue in issues:
            print(f"  - {issue}")

        if issues:
            failed = True

        report_lines.append(
            f"| {filename} | {len(df)} | {missing_count} | {status} |"
        )

    report_lines.extend([
        "",
        f"Overall result: **{'FAIL' if failed else 'PASS'}**",
        "",
    ])

    (report_dir / "partA_validation.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    if failed:
        raise SystemExit(1)

    print("\nAll Part A datasets passed validation.")
    print("Report saved to reports/partA_validation.md")


if __name__ == "__main__":
    main()