import argparse
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from edl.cli import (
    add_common_args,
    check_gpu,
    check_primary_environment,
    expected_run_identity,
    load_protocol,
)
from edl.config import require_frozen, resolve
from edl.constants import CLASS_TO_IDX
from edl.data.corruption import (
    condition_list,
    corrupted_dataset,
    load_corruption_manifest,
)
from edl.data.ham10000 import (
    build_eval_transform,
    find_image_paths,
    make_dataset,
    make_loader,
)
from edl.evaluation.predict import (
    load_bundle,
    predict_arrays,
    save_bundle,
)
from edl.frameworks import build_framework
from edl.training.checkpoint import (
    BEST,
    RunCheckpointer,
    check_identity,
    sync_file,
)
from edl.training.engine import RunSpec, load_best_model
from edl.training.manifest import RunStatus
from edl.utils.hashing import sha256_file


OUTPUT_NAME = "predictions_corruption_expanded.npz"


def predict(model, framework, dataset, cfg, device, seed):
    loader, _ = make_loader(
        dataset,
        cfg["training"]["batch_size"],
        cfg["data_loader"],
        seed=seed,
    )

    return predict_arrays(
        model,
        framework,
        loader,
        device,
        bool(cfg["data_loader"]["non_blocking_transfer"]),
    )


def validate_existing_bundle(path, expected, test_ids, condition_names):
    arrays, meta = load_bundle(path)

    check_identity(
        meta.get("identity", {}),
        expected,
        allow_commit_change=True,
    )

    if arrays["image_ids"].astype(str).tolist() != test_ids:
        raise ValueError("Existing expanded bundle has an image-order mismatch.")

    if arrays["conditions"].astype(str).tolist() != condition_names:
        raise ValueError("Existing expanded bundle has a condition-order mismatch.")

    print("Existing expanded bundle verified; skipping.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Expanded progressive corruption evaluation for all 144 primary runs."
    )
    add_common_args(parser)

    parser.add_argument(
        "--run-id",
        default=None,
        help="Evaluate one manifest run first; omit to evaluate all 144.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recalculate expanded prediction bundles only.",
    )
    parser.add_argument(
        "--require-gpu",
        default="T4",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 1. Verify frozen configuration and environment
    # --------------------------------------------------
    check_primary_environment()
    check_gpu(args.require_gpu)

    cfg, split_df, run_df, split_sha, commit = load_protocol(args)
    require_frozen(cfg)

    if len(run_df) != 144:
        raise RuntimeError(
            f"Expected the frozen 144-run manifest; found {len(run_df)}."
        )

    if len(split_df) != 10015:
        raise RuntimeError(
            f"Expected 10,015 split-manifest rows; found {len(split_df)}."
        )

    device = torch.device("cuda")

    # --------------------------------------------------
    # 2. Verify every primary run is eligible
    # --------------------------------------------------
    out_root = os.path.join(
        args.drive_root, "primary", "runs"
    )
    work_root = os.path.join(
        args.work_root, "primary", "runs"
    )

    status_by_id = {}
    not_ready = []

    for row in run_df.itertuples(index=False):
        drive_dir = os.path.join(out_root, row.run_id)
        status = RunStatus(drive_dir).read()

        eligible = (
            status.get("state") == "completed"
            or (
                status.get("state") == "cap_limited"
                and status.get("cap_limited_at_resource_ceiling") is True
            )
        )

        expected = expected_run_identity(
            row.run_id, cfg, split_sha, commit, "primary", False
        )

        if not eligible:
            not_ready.append(
                f"{row.run_id}={status.get('state', 'missing')}"
            )
            continue

        try:
            check_identity(
                status.get("identity", {}),
                expected,
                allow_commit_change=True,
            )
        except Exception as exc:
            not_ready.append(f"{row.run_id}=identity mismatch: {exc}")
            continue

        status_by_id[row.run_id] = status

    if not_ready:
        raise RuntimeError(
            "Evaluation blocked. Ineligible primary runs: "
            + "; ".join(not_ready[:10])
        )

    # --------------------------------------------------
    # 3. Select runs; do not modify the global manifest
    # --------------------------------------------------
    if args.run_id:
        selected = run_df[run_df["run_id"] == args.run_id].copy()

        if len(selected) != 1:
            raise ValueError(
                f"Run ID not found or duplicated: {args.run_id}"
            )
    else:
        selected = run_df.copy()

    print("Total primary runs:", len(run_df))
    print("Runs selected for evaluation:", len(selected))

    # --------------------------------------------------
    # 4. Validate test images and corruption manifest
    # --------------------------------------------------
    test = (
        split_df[split_df["split"] == "test"]
        .reset_index(drop=True)
    )

    if len(test) != 1436:
        raise RuntimeError(
            f"Expected 1,436 test images; found {len(test)}."
        )

    paths = find_image_paths(args.data_root)

    expected_ids_all = split_df["image_id"].astype(str).tolist()
    missing_images = set(expected_ids_all) - set(paths)

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} split images are missing. "
            f"Examples: {list(missing_images)[:5]}"
        )

    manifest_path = resolve(
        cfg["corruption"]["manifest"],
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )

    corruption_manifest = load_corruption_manifest(
        manifest_path,
        cfg["corruption"]["sha256"],
        test,
        paths,
        cfg,
    )

    # Exactly one clean plus twenty frozen corruption conditions
    conditions = [("clean", 0, 0.0)] + condition_list(cfg)
    condition_names = [
        f"{name}:{level}"
        for name, level, _ in conditions
    ]

    if len(condition_names) != 21:
        raise RuntimeError(
            f"Expected 21 conditions; found {len(condition_names)}."
        )

    test_ids = test["image_id"].astype(str).tolist()
    test_lesion_ids = test["lesion_id"].astype(str).tolist()
    expected_labels = (
        test["dx"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
    )

    print("Test images:", len(test))
    print("Corruption manifest rows:", len(corruption_manifest))
    print("Evaluation conditions:", len(conditions))
    print("Device:", device)

    subset = cfg["corruption"]["subset"]

    # --------------------------------------------------
    # 5. Evaluate each selected existing checkpoint
    # --------------------------------------------------
    for row in selected.itertuples(index=False):
        run_id = row.run_id

        drive_dir = os.path.join(out_root, run_id)
        work_dir = os.path.join(work_root, run_id)

        os.makedirs(work_dir, exist_ok=True)

        output_path = os.path.join(
            drive_dir, OUTPUT_NAME
        )

        local_output = os.path.join(
            work_dir, OUTPUT_NAME
        )

        expected = expected_run_identity(
            run_id, cfg, split_sha, commit, "primary", False
        )

        if os.path.isfile(output_path) and not args.overwrite:
            validate_existing_bundle(
                output_path,
                expected,
                test_ids,
                condition_names,
            )
            continue

        print(f"\n[{run_id}] Loading checkpoint...")

        spec = RunSpec(
            run_id,
            row.backbone,
            row.framework,
            row.augmentation,
            int(row.seed),
        )

        # Verify persistent checkpoint and its hash index
        checkpointer = RunCheckpointer(
            work_dir, drive_dir, expected
        )
        checkpoint = checkpointer.verify_drive_checkpoint(BEST)

        best_drive = os.path.join(drive_dir, BEST)
        best_local = os.path.join(work_dir, BEST)

        if (
            not os.path.isfile(best_local)
            or sha256_file(best_local) != sha256_file(best_drive)
        ):
            shutil.copyfile(best_drive, best_local)

        if sha256_file(best_local) != sha256_file(best_drive):
            raise RuntimeError(
                f"{run_id}: local checkpoint copy hash mismatch."
            )

        model, loaded_checkpoint = load_best_model(
            spec,
            cfg,
            best_local,
            device,
            expected,
        )

        if int(loaded_checkpoint["epoch"]) != int(checkpoint["epoch"]):
            raise RuntimeError(
                f"{run_id}: checkpoint epoch mismatch."
            )

        framework = build_framework(row.framework, cfg)

        # Identify whether this run belongs to original 24-run P4
        original_p4 = (
            row.backbone in subset["backbones"]
            and row.framework in subset["frameworks"]
            and row.augmentation in subset["augmentations"]
        )

        metadata = {
            "identity": expected,
            "run": spec.__dict__,
            "best_epoch": int(loaded_checkpoint["epoch"]),
            "evaluation": "p4_expansion_all_144",
            "analysis_group": (
                "original_protocol_v1_p4_subset"
                if original_p4
                else "post_primary_expansion"
            ),
            "corruption_manifest_sha256": cfg["corruption"]["sha256"],
        }

        stacks = {
            "probs": [],
            "native_uncertainty": [],
            "msp_uncertainty": [],
            "entropy": [],
        }

        labels = None

        for condition_index, (name, level, param) in enumerate(conditions, 1):
            if name == "clean":
                dataset = make_dataset(
                    split_df,
                    "test",
                    paths,
                    build_eval_transform(),
                )
            else:
                dataset = corrupted_dataset(
                    test,
                    paths,
                    name,
                    level,
                    param,
                    cfg["corruption"]["global_seed"],
                    corruption_manifest,
                )

            pred = predict(
                model,
                framework,
                dataset,
                cfg,
                device,
                spec.seed,
            )

            current_labels = np.asarray(
                pred["labels"], dtype=np.int64
            )

            if not np.array_equal(current_labels, expected_labels):
                raise ValueError(
                    f"{run_id}: label/order mismatch in {name}:{level}"
                )

            if labels is None:
                labels = current_labels
            elif not np.array_equal(labels, current_labels):
                raise ValueError(
                    f"{run_id}: labels changed between conditions."
                )

            for key in stacks:
                value = np.asarray(pred[key])

                if not np.isfinite(value).all():
                    raise ValueError(
                        f"{run_id}: non-finite values in {key}, "
                        f"condition {name}:{level}"
                    )

                stacks[key].append(value)

            print(
                f"[{run_id}] condition "
                f"{condition_index}/21: {name}:{level}"
            )

        arrays = {
            key: np.stack(values, axis=0)
            for key, values in stacks.items()
        }

        arrays["labels"] = labels
        arrays["image_ids"] = np.asarray(test_ids)
        arrays["lesion_ids"] = np.asarray(test_lesion_ids)
        arrays["conditions"] = np.asarray(condition_names)
        arrays["condition_params"] = np.asarray(
            [param for _, _, param in conditions],
            dtype=np.float32,
        )

        if not np.allclose(
            arrays["probs"].sum(axis=-1),
            1.0,
            atol=1e-4,
        ):
            raise ValueError(
                f"{run_id}: predicted probabilities do not sum to one."
            )

        # Save a distinct expanded output; never overwrite original files
        save_bundle(local_output, arrays, metadata)

        output_hash = sync_file(
            local_output,
            drive_dir,
        )

        print(
            f"[{run_id}] EXPANDED BUNDLE SAVED. "
            f"SHA256: {output_hash}"
        )

        del model, framework, arrays, stacks
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nExpanded corruption evaluation pass completed.")


if __name__ == "__main__":
    main()