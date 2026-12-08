# ============================================================================
# CELL 15B.2 — REFINED DATA SCARCITY TRAINING
# ============================================================================

import copy
import types
import time
import hashlib
import inspect
import numpy as np
import pandas as pd
import torch

from pathlib import Path

start15b2 = time.perf_counter()

print("=" * 75)
print("BIMLv3 — REFINED DATA SCARCITY TRAINING")
print("=" * 75)

assert all(checks15b1.values())
assert all(checks15.values())

LEVELS15b2 = [
    "Full_35",
    "Reduced_18",
    "Limited_9"
]

REDUCED_LEVELS15b2 = LEVELS15b2[1:]

# ----------------------------------------------------------------------------
# 1. Recover existing implementation
# ----------------------------------------------------------------------------

base_trainer15b2 = build_capacity_loss_trainer13c(
    WIDTH15b
)

base_globals15b2 = base_trainer15b2.__globals__

base_evaluator15b2 = base_globals15b2[
    "evaluate_bimlv3_09"
]

base_checkpoint15b2 = copy.deepcopy(
    base_globals15b2["initial_checkpoint09"]
)

original_train_indices15b2 = (
    train_indices08.clone()
)

original_norm15b2 = copy.deepcopy(
    normalization08
)

print("\nRECOVERED IMPLEMENTATION")
print("-" * 75)

print(
    "Trainer:",
    inspect.signature(base_trainer15b2)
)

print(
    "Subset normalization:",
    inspect.signature(fit_subset_normalization11)
)

print(
    "Normalized batch:",
    inspect.signature(get_normalized_batch11)
)

# ----------------------------------------------------------------------------
# 2. Protect existing checkpoints
# ----------------------------------------------------------------------------

protected_paths15b2 = [
    Path(p)
    for p in checkpoints15["Checkpoint"]
]

assert all(
    p.is_file()
    for p in protected_paths15b2
)

protected_hashes15b2 = {
    str(p): hashlib.sha256(
        p.read_bytes()
    ).hexdigest()
    for p in protected_paths15b2
}


# ----------------------------------------------------------------------------
# 3. Fit and verify subset-specific preprocessing
# ----------------------------------------------------------------------------

subset_norms15b2 = {}
normalization_records15b2 = []

def to_numpy15b2(value):

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


required_keys15b2 = {
    "static_mean",
    "static_std",
    "daily_mean",
    "daily_std",
    "target_mean",
    "target_std"
}

for level15b2 in LEVELS15b2:

    indices15b2 = scarcity_indices15b[level15b2]

    positions15b2 = (
        indices15b2.detach().cpu().numpy()
    )

    norm15b2 = fit_subset_normalization11(
        indices15b2
    )

    assert required_keys15b2.issubset(
        norm15b2.keys()
    )

    subset_norms15b2[level15b2] = (
        copy.deepcopy(norm15b2)
    )

    # Recover raw feature arrays.

    raw_static15b2 = np.asarray(
        static_raw08[positions15b2],
        dtype=np.float64
    )

    mask15b2 = to_numpy15b2(
        tensors08["mask"]
    )[positions15b2].astype(bool)

    raw_daily15b2 = np.asarray(
        daily_raw08[positions15b2][mask15b2],
        dtype=np.float64
    )

    raw_target15b2 = np.asarray(
        target_raw08[positions15b2],
        dtype=np.float64
    )

    # Recover the original Cell 08 affine transformation.

    original_static_mean15b2 = to_numpy15b2(
        original_norm15b2["static_mean"]
    )

    original_static_std15b2 = to_numpy15b2(
        original_norm15b2["static_std"]
    )

    original_daily_mean15b2 = to_numpy15b2(
        original_norm15b2["daily_mean"]
    )

    original_daily_std15b2 = to_numpy15b2(
        original_norm15b2["daily_std"]
    )

    # Compose the two affine transformations.
    # This recovers effective statistics in raw units.

    effective_static_mean15b2 = (
        original_static_mean15b2
        + original_static_std15b2
        * to_numpy15b2(norm15b2["static_mean"])
    )

    effective_static_std15b2 = (
        original_static_std15b2
        * to_numpy15b2(norm15b2["static_std"])
    )

    effective_daily_mean15b2 = (
        original_daily_mean15b2
        + original_daily_std15b2
        * to_numpy15b2(norm15b2["daily_mean"])
    )

    effective_daily_std15b2 = (
        original_daily_std15b2
        * to_numpy15b2(norm15b2["daily_std"])
    )

    # Independent statistics calculated directly
    # from the selected raw training observations.

    expected_static_mean15b2 = (
        raw_static15b2.mean(axis=0)
    )

    expected_static_std15b2 = (
        raw_static15b2.std(axis=0)
    )

    expected_daily_mean15b2 = (
        raw_daily15b2.mean(axis=0)
    )

    expected_daily_std15b2 = (
        raw_daily15b2.std(axis=0)
    )

    expected_target_mean15b2 = (
        raw_target15b2.mean()
    )

    expected_target_std15b2 = (
        raw_target15b2.std()
    )

    comparisons15b2 = {

        "Static_Mean": (
            effective_static_mean15b2,
            expected_static_mean15b2
        ),

        "Static_SD": (
            effective_static_std15b2,
            expected_static_std15b2
        ),

        "Daily_Mean": (
            effective_daily_mean15b2,
            expected_daily_mean15b2
        ),

        "Daily_SD": (
            effective_daily_std15b2,
            expected_daily_std15b2
        ),

        "Target_Mean": (
            to_numpy15b2(norm15b2["target_mean"]),
            expected_target_mean15b2
        ),

        "Target_SD": (
            to_numpy15b2(norm15b2["target_std"]),
            expected_target_std15b2
        )
    }

    record15b2 = {

        "Data_Level": level15b2,

        "Training_Samples": len(indices15b2),

        "Valid_Daily_Records": len(raw_daily15b2),

        "Target_Mean": float(
            to_numpy15b2(norm15b2["target_mean"]).item()
        ),

        "Target_SD": float(
            to_numpy15b2(norm15b2["target_std"]).item()
        )
    }

    for statistic15b2, (
        actual15b2,
        expected15b2
    ) in comparisons15b2.items():

        error15b2 = float(
            np.max(
                np.abs(actual15b2 - expected15b2)
            )
        )

        record15b2[
            f"{statistic15b2}_Error"
        ] = error15b2

        assert np.allclose(

            actual15b2,

            expected15b2,

            rtol=1e-5,

            atol=1e-5

        ), (
            f"{level15b2}: {statistic15b2} "
            f"discrepancy = {error15b2}"
        )

    for key15b2 in required_keys15b2:

        values15b2 = to_numpy15b2(
            norm15b2[key15b2]
        )

        assert np.isfinite(values15b2).all()

        if key15b2.endswith("_std"):

            assert (values15b2 > 0).all()

    record15b2["Status"] = "PASS"

    normalization_records15b2.append(
        record15b2
    )

    del raw_static15b2
    del raw_daily15b2
    del raw_target15b2


normalization_audit15b2 = pd.DataFrame(
    normalization_records15b2
)

print("\nCORRECTED SUBSET NORMALIZATION AUDIT")
print("-" * 75)

display(normalization_audit15b2)

assert normalization_audit15b2[
    "Status"
].eq("PASS").all()

# ----------------------------------------------------------------------------
# Verify full-data preprocessing compatibility.
# Compare the actual transformed tensors, rather than
# normalization parameters expressed in different spaces.
# ----------------------------------------------------------------------------

full_indices15b2 = scarcity_indices15b["Full_35"]

full_original_batch15b2 = get_batch08(
    full_indices15b2
)

full_recovered_batch15b2 = get_normalized_batch11(

    full_indices15b2,

    subset_norms15b2["Full_35"]
)

full_mask15b2 = full_original_batch15b2["mask"]

full_compatibility_records15b2 = []

for key15b2 in ["static", "daily", "target"]:

    original_values15b2 = (
        full_original_batch15b2[key15b2]
    )

    recovered_values15b2 = (
        full_recovered_batch15b2[key15b2]
    )

    if key15b2 == "daily":

        original_values15b2 = (
            original_values15b2[full_mask15b2]
        )

        recovered_values15b2 = (
            recovered_values15b2[full_mask15b2]
        )

    difference15b2 = float(

        (
            original_values15b2
            - recovered_values15b2
        ).abs().max().item()
    )

    compatible15b2 = torch.allclose(

        original_values15b2,

        recovered_values15b2,

        rtol=1e-5,

        atol=1e-5
    )

    full_compatibility_records15b2.append({

        "Tensor": key15b2,

        "Maximum_Absolute_Difference":
            difference15b2,

        "Status": (
            "PASS" if compatible15b2 else "FAIL"
        )
    })

full_compatibility15b2 = pd.DataFrame(
    full_compatibility_records15b2
)

print("\nFULL-DATA PREPROCESSING COMPATIBILITY")
print("-" * 75)

display(full_compatibility15b2)

assert full_compatibility15b2[
    "Status"
].eq("PASS").all()

del full_original_batch15b2
del full_recovered_batch15b2

normalization_audit15b2.to_csv(

    V3_SCARCITY_DIR15b
    / "corrected_normalization_audit.csv",

    index=False
)

full_compatibility15b2.to_csv(

    V3_SCARCITY_DIR15b
    / "full_preprocessing_compatibility.csv",

    index=False
)

print("\nSubset-specific preprocessing verified.")
print("Full-data preprocessing compatibility verified.")


# ----------------------------------------------------------------------------
# 4. Construct subset-specific batch functions
# ----------------------------------------------------------------------------

def build_subset_batch15b2(norm):

    local_norm = copy.deepcopy(norm)

    def subset_batch(indices):

        return get_normalized_batch11(
            indices,
            local_norm
        )

    return subset_batch


subset_batches15b2 = {

    level: build_subset_batch15b2(norm)

    for level, norm
    in subset_norms15b2.items()
}

# Verify standardized inputs and target reconstruction.

batch_audit_records15b2 = []

for level15b2 in LEVELS15b2:

    indices15b2 = scarcity_indices15b[
        level15b2
    ]

    norm15b2 = subset_norms15b2[
        level15b2
    ]

    batch15b2 = subset_batches15b2[
        level15b2
    ](indices15b2)

    static15b2 = batch15b2["static"]

    daily15b2 = batch15b2["daily"][
        batch15b2["mask"].bool()
    ]

    target15b2 = batch15b2["target"]

    static_mean_error15b2 = float(
        static15b2.mean(dim=0)
        .abs().max().item()
    )

    daily_mean_error15b2 = float(
        daily15b2.mean(dim=0)
        .abs().max().item()
    )

    target_mean_error15b2 = float(
        target15b2.mean().abs().item()
    )

    recovered_target15b2 = (

        target15b2.detach().cpu().numpy()

        * float(
            to_numpy15b2(
                norm15b2["target_std"]
            ).item()
        )

        + float(
            to_numpy15b2(
                norm15b2["target_mean"]
            ).item()
        )
    )

    expected_target15b2 = target_raw08[
        indices15b2.detach().cpu().numpy()
    ]

    reconstruction_error15b2 = float(

        np.max(np.abs(

            recovered_target15b2.reshape(-1)

            - expected_target15b2.reshape(-1)
        ))
    )

    assert static_mean_error15b2 < 1e-4
    assert daily_mean_error15b2 < 1e-4
    assert target_mean_error15b2 < 1e-4

    assert np.allclose(

        recovered_target15b2.reshape(-1),

        expected_target15b2.reshape(-1),

        rtol=1e-5,
        atol=1e-4
    )

    batch_audit_records15b2.append({

        "Data_Level": level15b2,

        "Static_Mean_Error":
            static_mean_error15b2,

        "Daily_Mean_Error":
            daily_mean_error15b2,

        "Target_Mean_Error":
            target_mean_error15b2,

        "Target_Reconstruction_Error":
            reconstruction_error15b2
    })

    del batch15b2
    del static15b2
    del daily15b2
    del target15b2

batch_audit15b2 = pd.DataFrame(
    batch_audit_records15b2
)

print("\nNORMALIZED BATCH AUDIT")
print("-" * 75)

display(batch_audit15b2)

# ----------------------------------------------------------------------------
# 5. Recover the original evaluator implementation
# ----------------------------------------------------------------------------
# The evaluator is decorated with torch.no_grad().
# Clone the underlying function, not its decorator wrapper.

raw_evaluator15b2 = inspect.unwrap(
    base_evaluator15b2
)

assert "get_batch08" in (
    raw_evaluator15b2.__code__.co_names
)

assert "target_mean08" in (
    raw_evaluator15b2.__code__.co_names
)

assert "target_std08" in (
    raw_evaluator15b2.__code__.co_names
)

def clone_function15b2(function, local_globals, name):

    cloned = types.FunctionType(

        function.__code__,

        local_globals,

        name=name,

        argdefs=function.__defaults__,

        closure=function.__closure__
    )

    cloned.__kwdefaults__ = copy.deepcopy(
        function.__kwdefaults__
    )

    return cloned


# ----------------------------------------------------------------------------
# 6. Construct isolated reduced-data trainers
# ----------------------------------------------------------------------------

def build_scarcity_trainer15b2(level, seed):

    local_globals = dict(
        base_globals15b2
    )

    norm = copy.deepcopy(
        subset_norms15b2[level]
    )

    indices = scarcity_indices15b[level]

    batch_function = subset_batches15b2[level]

    output_dir = (

        V3_SCARCITY_DIR15b

        / "models"

        / level

        / f"seed_{seed}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = copy.deepcopy(
        base_checkpoint15b2
    )

    checkpoint["model_state_dict"] = (
        copy.deepcopy(seed_states15[seed])
    )

    if "normalization" in checkpoint:

        checkpoint["normalization"] = (
            copy.deepcopy(norm)
        )

    local_evaluation_sets = copy.copy(
        evaluation_sets09
    )

    # Replace only the training evaluation partition.

    training_keys = [

        key

        for key, value
        in local_evaluation_sets.items()

        if torch.is_tensor(value)

        and torch.equal(
            value.cpu(),
            original_train_indices15b2.cpu()
        )
    ]

    assert len(training_keys) == 1, (
        f"Training evaluation partition not "
        f"uniquely identified: {training_keys}"
    )

    local_evaluation_sets[
        training_keys[0]
    ] = indices

    # Clone the evaluator with subset-specific
    # preprocessing and inverse transformation.

    evaluator_globals = dict(
        raw_evaluator15b2.__globals__
    )

    evaluator_globals.update({

        "get_batch08": batch_function,

        "target_mean08": float(
            to_numpy15b2(
                norm["target_mean"]
            ).item()
        ),

        "target_std08": float(
            to_numpy15b2(
                norm["target_std"]
            ).item()
        ),

        "normalization08": norm
    })

    local_evaluator = clone_function15b2(

        raw_evaluator15b2,

        evaluator_globals,

        f"evaluate_{level}_{seed}"
    )

    local_evaluator = torch.no_grad()(
        local_evaluator
    )

    local_globals.update({

        "SEED09": int(seed),

        "train_indices08": indices,

        "get_batch08": batch_function,

        "normalization08": norm,

        "evaluate_bimlv3_09": local_evaluator,

        "evaluation_sets09": local_evaluation_sets,

        "initial_checkpoint09": checkpoint,

        "V3_LOSS_MODEL_DIR12": output_dir
    })

    trainer = clone_function15b2(

        base_trainer15b2,

        local_globals,

        f"train_{level}_{seed}"
    )

    return trainer, output_dir


# ----------------------------------------------------------------------------
# 7. Preflight audit — no optimizer updates
# ----------------------------------------------------------------------------

preflight_records15b2 = []

for level15b2 in REDUCED_LEVELS15b2:

    probe_trainer15b2, _ = (
        build_scarcity_trainer15b2(
            level15b2,
            42
        )
    )

    probe_globals15b2 = (
        probe_trainer15b2.__globals__
    )

    probe_indices15b2 = (
        probe_globals15b2["train_indices08"]
    )

    probe_model15b2 = BIMLv3ForecastNetwork(

        static_dim=len(STATIC_FEATURES08),

        daily_dim=len(DAILY_FEATURES08),

        hidden_dim=WIDTH15b

    ).to(
        device=DEVICE08,
        dtype=DTYPE08
    )

    probe_model15b2.load_state_dict(

        probe_globals15b2[
            "initial_checkpoint09"
        ]["model_state_dict"],

        strict=True
    )

    probe_metrics15b2, probe_predictions15b2 = (

        probe_globals15b2[
            "evaluate_bimlv3_09"
        ](

            probe_model15b2,

            probe_indices15b2[:8]
        )
    )

    assert len(probe_predictions15b2) == 8

    assert np.isfinite(
        probe_predictions15b2
    ).all()

    assert np.isfinite(
        probe_metrics15b2["MAE"]
    )

    assert probe_globals15b2[
        "joint_loss12"
    ] is base_globals15b2["joint_loss12"]

    assert torch.equal(

        probe_globals15b2[
            "temporal_val_indices08"
        ],

        temporal_val_indices08
    )

    assert torch.equal(

        probe_globals15b2[
            "geo_val_indices08"
        ],

        geo_val_indices08
    )

    preflight_records15b2.append({

        "Data_Level": level15b2,

        "Training_Samples": len(
            probe_indices15b2
        ),

        "Probe_Predictions": len(
            probe_predictions15b2
        ),

        "Probe_MAE": probe_metrics15b2["MAE"],

        "Status": "PASS"
    })

    del probe_model15b2

preflight15b2 = pd.DataFrame(
    preflight_records15b2
)

print("\nTRAINER PREFLIGHT AUDIT")
print("-" * 75)

display(preflight15b2)

# ----------------------------------------------------------------------------
# 8. Reuse full-data experiments
# ----------------------------------------------------------------------------

def add_level_metadata15b2(frame, level):

    result = frame.copy()

    result["Data_Level"] = level

    result["Training_Countries"] = (
        COUNTRY_LEVELS15b[level]
    )

    result["Training_Observations"] = (
        len(scarcity_indices15b[level])
    )

    result["Data_Availability_pct"] = (

        100.0

        * len(scarcity_indices15b[level])

        / 525
    )

    return result


metrics_register15b2 = [

    add_level_metadata15b2(
        metrics15,
        "Full_35"
    )
]

predictions_register15b2 = [

    add_level_metadata15b2(
        predictions15,
        "Full_35"
    )
]

runs_register15b2 = [

    add_level_metadata15b2(
        runs15,
        "Full_35"
    )
]

checkpoints_register15b2 = [

    add_level_metadata15b2(
        checkpoints15,
        "Full_35"
    )
]

history_register15b2 = []

# ----------------------------------------------------------------------------
# 9. Train the twenty reduced-data configurations
# ----------------------------------------------------------------------------

print("\nSTARTING REDUCED-DATA TRAINING")
print("=" * 75)

completed15b2 = 0

for level15b2 in REDUCED_LEVELS15b2:

    for seed15b2 in SEEDS15b:

        trainer15b2, run_dir15b2 = (

            build_scarcity_trainer15b2(
                level15b2,
                seed15b2
            )
        )

        for weight15b2 in BIO_WEIGHTS15b:

            expected_hash15b2 = state_hash15(
                seed_states15[seed15b2]
            )

            assert state_hash15(

                trainer15b2.__globals__[
                    "initial_checkpoint09"
                ]["model_state_dict"]

            ) == expected_hash15b2

            print("\n" + "=" * 75)

            print(

                f"LEVEL: {level15b2} | "

                f"SEED: {seed15b2} | "

                f"LAMBDA: {weight15b2:g}"
            )

            print("=" * 75)

            (
                run_metrics15b2,
                run_history15b2,
                run_predictions15b2,
                run_summary15b2,
                run_checkpoint15b2

            ) = trainer15b2(

                weight15b2,

                LOSS15b,

                LOSS_SCALE15b
            )

            model_name15b2 = (

                "Matched_NN"

                if weight15b2 == 0

                else "BIMLv3"
            )

            metadata15b2 = {

                "Seed": seed15b2,

                "Lambda_Bio": weight15b2,

                "Model": model_name15b2,

                "Hidden_Dimension": WIDTH15b,

                "Predictive_Loss": LOSS15b,

                "Predictive_Loss_Scale":
                    LOSS_SCALE15b,

                "Scarcity_Source":
                    "Cell_15B.2"
            }

            run_frames15b2 = {

                "metrics": run_metrics15b2,

                "history": run_history15b2,

                "predictions": run_predictions15b2,

                "summary": pd.DataFrame(
                    [run_summary15b2]
                ),

                "checkpoint": pd.DataFrame([{

                    "Checkpoint":
                        str(run_checkpoint15b2)
                }])
            }

            for name15b2, frame15b2 in (
                run_frames15b2.items()
            ):

                for key15b2, value15b2 in (
                    metadata15b2.items()
                ):

                    frame15b2[key15b2] = (
                        value15b2
                    )

                run_frames15b2[name15b2] = (

                    add_level_metadata15b2(
                        frame15b2,
                        level15b2
                    )
                )

            # Verify exact sample membership.

            expected_ids15b2 = {

                "Internal_Training": set(

                    scarcity_frames15b[
                        level15b2
                    ]["Sample_ID"]
                ),

                "Internal_Temporal_Validation":
                    set(
                        temporal_fixed15b[
                            "Sample_ID"
                        ]
                    ),

                "Internal_Geographical_Validation":
                    set(
                        geo_fixed15b[
                            "Sample_ID"
                        ]
                    )
            }

            prediction_frame15b2 = (
                run_frames15b2["predictions"]
            )

            assert set(

                prediction_frame15b2[
                    "Evaluation_Partition"
                ]

            ) == set(expected_ids15b2)

            for partition15b2, group15b2 in (

                prediction_frame15b2.groupby(
                    "Evaluation_Partition"
                )
            ):

                assert set(

                    group15b2["Sample_ID"]

                ) == expected_ids15b2[
                    partition15b2
                ]

                assert not group15b2[
                    "Sample_ID"
                ].duplicated().any()

            assert Path(
                run_checkpoint15b2
            ).is_file()

            assert state_hash15(

                trainer15b2.__globals__[
                    "initial_checkpoint09"
                ]["model_state_dict"]

            ) == expected_hash15b2

            # Save every completed run immediately.

            prefix15b2 = (
                f"lambda_{weight15b2:g}"
            )

            for name15b2, frame15b2 in (
                run_frames15b2.items()
            ):

                frame15b2.to_csv(

                    run_dir15b2

                    / f"{prefix15b2}_{name15b2}.csv",

                    index=False
                )

            metrics_register15b2.append(
                run_frames15b2["metrics"]
            )

            predictions_register15b2.append(
                run_frames15b2["predictions"]
            )

            history_register15b2.append(
                run_frames15b2["history"]
            )

            runs_register15b2.append(
                run_frames15b2["summary"]
            )

            checkpoints_register15b2.append(
                run_frames15b2["checkpoint"]
            )

            completed15b2 += 1

            print(
                f"\nCompleted reduced-data runs: "
                f"{completed15b2}/20"
            )

# ----------------------------------------------------------------------------
# 10. Consolidate all thirty configurations
# ----------------------------------------------------------------------------

metrics15b2 = pd.concat(
    metrics_register15b2,
    ignore_index=True
)

predictions15b2 = pd.concat(
    predictions_register15b2,
    ignore_index=True
)

runs15b2 = pd.concat(
    runs_register15b2,
    ignore_index=True
)

checkpoints15b2 = pd.concat(
    checkpoints_register15b2,
    ignore_index=True
)

history15b2 = pd.concat(
    history_register15b2,
    ignore_index=True
)

# ----------------------------------------------------------------------------
# 11. Aggregate predictive performance
# ----------------------------------------------------------------------------

aggregate15b2 = (

    metrics15b2.groupby(

        [
            "Data_Level",
            "Training_Countries",
            "Training_Observations",
            "Model",
            "Lambda_Bio",
            "Partition"
        ],

        as_index=False
    )

    .agg(

        Repetitions=("Seed", "nunique"),

        MAE_Mean=("MAE", "mean"),

        MAE_SD=("MAE", "std"),

        RMSE_Mean=("RMSE", "mean"),

        RMSE_SD=("RMSE", "std"),

        Biological_Loss_Mean=(
            "Biological_Loss",
            "mean"
        ),

        Biological_Loss_SD=(
            "Biological_Loss",
            "std"
        )
    )

    .sort_values(

        [
            "Training_Countries",
            "Partition",
            "Lambda_Bio"
        ],

        ascending=[False, True, True]
    )
)

geo_aggregate15b2 = aggregate15b2[

    aggregate15b2["Partition"]

    == "Internal_Geographical_Validation"

].reset_index(drop=True)

print("\nGEOGRAPHICAL DATA EFFICIENCY")
print("-" * 75)

display(geo_aggregate15b2)

# ----------------------------------------------------------------------------
# 12. Paired biological contribution
# ----------------------------------------------------------------------------

paired_records15b2 = []

for (
    level15b2,
    seed15b2,
    partition15b2

), group15b2 in metrics15b2.groupby(

    [
        "Data_Level",
        "Seed",
        "Partition"
    ]
):

    assert len(group15b2) == 2

    nn15b2 = group15b2[
        group15b2["Lambda_Bio"] == 0
    ].iloc[0]

    biml15b2 = group15b2[
        group15b2["Lambda_Bio"] == 10
    ].iloc[0]

    paired_records15b2.append({

        "Data_Level": level15b2,

        "Training_Countries":
            COUNTRY_LEVELS15b[level15b2],

        "Seed": seed15b2,

        "Partition": partition15b2,

        "NN_MAE": nn15b2["MAE"],

        "BIML_MAE": biml15b2["MAE"],

        "NN_RMSE": nn15b2["RMSE"],

        "BIML_RMSE": biml15b2["RMSE"],

        "MAE_Improvement_pct": (

            100

            * (nn15b2["MAE"] - biml15b2["MAE"])

            / max(nn15b2["MAE"], 1e-12)
        ),

        "RMSE_Improvement_pct": (

            100

            * (nn15b2["RMSE"] - biml15b2["RMSE"])

            / max(nn15b2["RMSE"], 1e-12)
        ),

        "Bio_Reduction_pct": (

            100

            * (
                nn15b2["Biological_Loss"]

                - biml15b2["Biological_Loss"]
            )

            / max(
                nn15b2["Biological_Loss"],
                1e-12
            )
        )
    })

paired15b2 = pd.DataFrame(
    paired_records15b2
)

paired_summary15b2 = (

    paired15b2.groupby(

        [
            "Data_Level",
            "Training_Countries",
            "Partition"
        ],

        as_index=False
    )

    .agg(

        Seeds=("Seed", "nunique"),

        MAE_Improvement_Mean_pct=(
            "MAE_Improvement_pct", "mean"
        ),

        MAE_Improvement_SD_pct=(
            "MAE_Improvement_pct", "std"
        ),

        RMSE_Improvement_Mean_pct=(
            "RMSE_Improvement_pct", "mean"
        ),

        Bio_Reduction_Mean_pct=(
            "Bio_Reduction_pct", "mean"
        ),

        MAE_Wins=(

            "MAE_Improvement_pct",

            lambda values: int((values > 0).sum())
        ),

        RMSE_Wins=(

            "RMSE_Improvement_pct",

            lambda values: int((values > 0).sum())
        )
    )

    .sort_values(
        "Training_Countries",
        ascending=False
    )
)

print("\nPAIRED GEOGRAPHICAL BIOLOGICAL CONTRIBUTION")
print("-" * 75)

display(

    paired_summary15b2[

        paired_summary15b2["Partition"]

        == "Internal_Geographical_Validation"
    ]
)

# ----------------------------------------------------------------------------
# 13. Data efficiency relative to full training
# ----------------------------------------------------------------------------

degradation_records15b2 = []

for model15b2, group15b2 in (
    geo_aggregate15b2.groupby("Model")
):

    reference15b2 = group15b2[

        group15b2["Data_Level"] == "Full_35"

    ].iloc[0]

    for _, row15b2 in group15b2.iterrows():

        degradation_records15b2.append({

            "Model": model15b2,

            "Data_Level":
                row15b2["Data_Level"],

            "Training_Countries":
                row15b2["Training_Countries"],

            "Geographical_MAE":
                row15b2["MAE_Mean"],

            "Geographical_RMSE":
                row15b2["RMSE_Mean"],

            "MAE_Degradation_pct": (

                100 * (

                    row15b2["MAE_Mean"]

                    / reference15b2["MAE_Mean"]

                    - 1
                )
            ),

            "RMSE_Degradation_pct": (

                100 * (

                    row15b2["RMSE_Mean"]

                    / reference15b2["RMSE_Mean"]

                    - 1
                )
            )
        })

degradation15b2 = pd.DataFrame(
    degradation_records15b2
)

print("\nPERFORMANCE DEGRADATION UNDER DATA SCARCITY")
print("-" * 75)

display(degradation15b2)

# ----------------------------------------------------------------------------
# 14. Separate seen and excluded validation countries
# ----------------------------------------------------------------------------

temporal_predictions15b2 = predictions15b2[

    predictions15b2["Evaluation_Partition"]

    == "Internal_Temporal_Validation"

].copy()

temporal_predictions15b2 = (

    temporal_predictions15b2.merge(

        validation_membership15b[
            [
                "Data_Level",
                "Sample_ID",
                "Country_Status"
            ]
        ],

        on=["Data_Level", "Sample_ID"],

        how="left",

        validate="many_to_one"
    )
)

assert temporal_predictions15b2[
    "Country_Status"
].notna().all()

# Recover observed incidence from the fixed development
# index, independently of prediction column naming.

observed_lookup15b2 = (

    development08.set_index("Sample_ID")[
        "Target_Incidence"
    ]
)

temporal_predictions15b2["Observed_Reference"] = (

    temporal_predictions15b2["Sample_ID"].map(
        observed_lookup15b2
    )
)

temporal_predictions15b2["Error"] = (

    temporal_predictions15b2[
        "Predicted_Incidence"
    ]

    - temporal_predictions15b2[
        "Observed_Reference"
    ]
)

temporal_predictions15b2["Absolute_Error"] = (

    temporal_predictions15b2["Error"].abs()
)

temporal_predictions15b2["Squared_Error"] = (

    temporal_predictions15b2["Error"] ** 2
)

country_status_metrics15b2 = (

    temporal_predictions15b2.groupby(

        [
            "Data_Level",
            "Model",
            "Seed",
            "Country_Status"
        ],

        as_index=False
    )

    .agg(

        N=("Sample_ID", "size"),

        MAE=("Absolute_Error", "mean"),

        MSE=("Squared_Error", "mean")
    )
)

country_status_metrics15b2["RMSE"] = np.sqrt(

    country_status_metrics15b2["MSE"]
)

country_status_summary15b2 = (

    country_status_metrics15b2.groupby(

        [
            "Data_Level",
            "Model",
            "Country_Status"
        ],

        as_index=False
    )

    .agg(

        Seeds=("Seed", "nunique"),

        Observations=("N", "first"),

        MAE_Mean=("MAE", "mean"),

        MAE_SD=("MAE", "std"),

        RMSE_Mean=("RMSE", "mean"),

        RMSE_SD=("RMSE", "std")
    )
)

print("\nSEEN VERSUS EXCLUDED VALIDATION COUNTRIES")
print("-" * 75)

display(country_status_summary15b2)

# ----------------------------------------------------------------------------
# 15. Experimental integrity audit
# ----------------------------------------------------------------------------

expected_predictions15b2 = (

    10 * (525 + 105 + 15)

    + 10 * (270 + 105 + 15)

    + 10 * (135 + 105 + 15)
)

checks15b2 = {

    "Twenty new training runs":
        completed15b2 == 20,

    "Thirty total configurations":
        len(runs15b2) == 30,

    "Ninety evaluation records":
        len(metrics15b2) == 90,

    "Correct total prediction count":
        len(predictions15b2)
        == expected_predictions15b2,

    "No duplicate configurations":
        not runs15b2.duplicated(

            ["Data_Level", "Seed", "Lambda_Bio"]

        ).any(),

    "No duplicate predictions":
        not predictions15b2.duplicated(

            [
                "Data_Level",
                "Seed",
                "Lambda_Bio",
                "Sample_ID"
            ]

        ).any(),

    "Five seeds per model and data level":
        aggregate15b2["Repetitions"]
        .eq(5).all(),

    "Finite predictive metrics":
        np.isfinite(
            metrics15b2[["MAE", "RMSE"]]
            .to_numpy()
        ).all(),

    "Finite biological residuals":
        np.isfinite(
            metrics15b2["Biological_Loss"]
        ).all(),

    "Finite predictions":
        np.isfinite(
            predictions15b2["Predicted_Incidence"]
        ).all(),

    "Nonnegative predictions":
        predictions15b2["Predicted_Incidence"]
        .ge(0).all(),

    "External countries protected":
        not predictions15b2["M49"]
        .isin(geo_test_ids).any(),

    "External test years protected":
        predictions15b2["Target_Year"]
        .le(2020).all(),

    "Original training indices preserved":
        torch.equal(
            train_indices08,
            original_train_indices15b2
        ),

    "Original normalization preserved":
        all(

            np.array_equal(

                to_numpy15b2(
                    normalization08[key]
                ),

                to_numpy15b2(
                    original_norm15b2[key]
                )
            )

            for key in required_keys15b2
        ),

    "Previous checkpoints preserved":
        all(

            hashlib.sha256(

                Path(path).read_bytes()

            ).hexdigest() == digest

            for path, digest
            in protected_hashes15b2.items()
        ),

    "All new checkpoints available":
        all(

            Path(p).is_file()

            for p in checkpoints15b2[
                "Checkpoint"
            ]
        ),

    "Subset preprocessing verified":
        len(normalization_audit15b2) == 3,

    "Trainer preflight passed":
        preflight15b2["Status"].eq("PASS").all()
}

audit15b2 = pd.DataFrame([

    {
        "Validation": name,

        "Status": "PASS" if passed else "FAIL"
    }

    for name, passed in checks15b2.items()
])

print("\nEXPERIMENTAL INTEGRITY AUDIT")
print("-" * 75)

display(audit15b2)

assert all(checks15b2.values())

# ----------------------------------------------------------------------------
# 16. Save consolidated experimental results
# ----------------------------------------------------------------------------

outputs15b2 = {

    "normalization_audit": normalization_audit15b2,

    "batch_audit": batch_audit15b2,

    "trainer_preflight": preflight15b2,

    "metrics": metrics15b2,

    "predictions": predictions15b2,

    "runs": runs15b2,

    "checkpoints": checkpoints15b2,

    "new_training_history": history15b2,

    "aggregate_performance": aggregate15b2,

    "geographical_performance": geo_aggregate15b2,

    "paired_contribution": paired15b2,

    "paired_summary": paired_summary15b2,

    "performance_degradation": degradation15b2,

    "country_status_metrics": country_status_metrics15b2,

    "country_status_summary": country_status_summary15b2,

    "training_audit": audit15b2
}

for name15b2, frame15b2 in (
    outputs15b2.items()
):

    frame15b2.to_csv(

        V3_SCARCITY_DIR15b

        / f"scarcity_{name15b2}.csv",

        index=False
    )

# ----------------------------------------------------------------------------
# 17. Final summary
# ----------------------------------------------------------------------------

elapsed15b2 = (
    time.perf_counter() - start15b2
)

print("\n" + "=" * 75)
print("CELL 15B.2 SUMMARY")
print("=" * 75)

print("\nGEOGRAPHICAL PERFORMANCE")
display(geo_aggregate15b2)

print("\nPAIRED BIOLOGICAL CONTRIBUTION")

display(

    paired_summary15b2[

        paired_summary15b2["Partition"]

        == "Internal_Geographical_Validation"
    ]
)

print("\nPERFORMANCE DEGRADATION")
display(degradation15b2)

print("\nCOUNTRY STATUS PERFORMANCE")
display(country_status_summary15b2)

print("Training countries       : 35 / 18 / 9")
print("Training observations    : 525 / 270 / 135")
print("Existing runs reused     : 10")
print("New training runs        :", completed15b2)
print("Total configurations     :", len(runs15b2))
print("Total predictions        :", len(predictions15b2))
print("Preprocessing refitted   : Yes")
print("Biological equations     : Unchanged")
print("External test evaluated  : No")

print(

    f"Checks passed            : "

    f"{sum(checks15b2.values())}/{len(checks15b2)}"
)

print(

    f"Execution time           : "

    f"{elapsed15b2 / 60:.2f} minutes"
)

print(
    "Results directory        :",
    V3_SCARCITY_DIR15b
)

print("CELL 15B.2               : COMPLETED")
print("=" * 75)