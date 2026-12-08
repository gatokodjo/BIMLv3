for frame15b3 in [history15b3, summary15b3]:

    frame15b3["Seed"] = pd.to_numeric(
        frame15b3["Seed"]
    ).astype(int)

    frame15b3["Lambda_Bio"] = pd.to_numeric(
        frame15b3["Lambda_Bio"]
    )

history15b3["Epoch"] = pd.to_numeric(
    history15b3["Epoch"]
).astype(int)

summary15b3["Best_Epoch"] = pd.to_numeric(
    summary15b3["Best_Epoch"]
).astype(int)

LEVELS15b3 = [
    "Full_35",
    "Reduced_18",
    "Limited_9"
]

REDUCED_LEVELS15b3 = [
    "Reduced_18",
    "Limited_9"
]

history15b3 = history15b3.loc[

    history15b3["Data_Level"].isin(LEVELS15b3)

    & history15b3["Lambda_Bio"].isin([0, 10])

    & history15b3["Seed"].isin(range(42, 47))

].copy()

summary15b3 = summary15b3.loc[

    summary15b3["Data_Level"].isin(LEVELS15b3)

    & summary15b3["Lambda_Bio"].isin([0, 10])

    & summary15b3["Seed"].isin(range(42, 47))

].copy()

reduced_summary15b3 = summary15b3.loc[
    summary15b3["Data_Level"].isin(
        REDUCED_LEVELS15b3
    )
].copy()

assert len(reduced_summary15b3) == 20

assert not summary15b3.duplicated(
    keys15b3
).any()

print("\nRECOVERED EXPERIMENT SIZE")
print("-" * 75)

print("History records:", len(history15b3))
print("Run summaries:", len(summary15b3))
print("Reduced-data runs:", len(reduced_summary15b3))

# ----------------------------------------------------------------------------
# 4. Audit checkpoint selection
# ----------------------------------------------------------------------------

checkpoint_records15b3 = []

for _, run15b3 in summary15b3.iterrows():

    selected15b3 = history15b3.loc[

        history15b3["Data_Level"].eq(
            run15b3["Data_Level"]
        )

        & history15b3["Seed"].eq(
            run15b3["Seed"]
        )

        & history15b3["Lambda_Bio"].eq(
            run15b3["Lambda_Bio"]
        )

    ].sort_values("Epoch")

    if selected15b3.empty:

        continue

    assert np.isfinite(
        selected15b3["Validation_Score"]
    ).all()

    best_epoch15b3 = int(
        run15b3["Best_Epoch"]
    )

    initial15b3 = selected15b3.loc[
        selected15b3["Epoch"].eq(0)
    ]

    trained15b3 = selected15b3.loc[
        selected15b3["Epoch"].gt(0)
    ]

    best_row15b3 = selected15b3.loc[
        selected15b3["Epoch"].eq(
            best_epoch15b3
        )
    ]

    initial_score15b3 = (

        float(
            initial15b3["Validation_Score"].iloc[0]
        )

        if len(initial15b3)

        else np.nan
    )

    best_score15b3 = (

        float(
            best_row15b3["Validation_Score"].iloc[0]
        )

        if len(best_row15b3)

        else np.nan
    )

    best_trained_score15b3 = (

        float(
            trained15b3["Validation_Score"].min()
        )

        if len(trained15b3)

        else np.nan
    )

    final_score15b3 = float(
        selected15b3["Validation_Score"].iloc[-1]
    )

    record15b3 = {

        "Data_Level": run15b3["Data_Level"],

        "Seed": int(run15b3["Seed"]),

        "Lambda_Bio": run15b3["Lambda_Bio"],

        "Model": (
            "Matched_NN"
            if run15b3["Lambda_Bio"] == 0
            else "BIMLv3"
        ),

        "Best_Epoch": best_epoch15b3,

        "Final_Epoch": int(
            selected15b3["Epoch"].max()
        ),

        "Epoch_Zero_Selected": (
            best_epoch15b3 == 0
        ),

        "Initial_Score": initial_score15b3,

        "Selected_Score": best_score15b3,

        "Best_Trained_Score":
            best_trained_score15b3,

        "Final_Score": final_score15b3,

        "Initial_History_Available":
            len(initial15b3) > 0,

        "Selected_History_Available":
            len(best_row15b3) > 0
    }

    record15b3["Score_Improvement_pct"] = (

        100 * (
            initial_score15b3 - best_score15b3
        ) / initial_score15b3

        if np.isfinite(initial_score15b3)
        and initial_score15b3 > 0

        else np.nan
    )

    record15b3["Best_Trained_Improvement_pct"] = (

        100 * (
            initial_score15b3
            - best_trained_score15b3
        ) / initial_score15b3

        if np.isfinite(initial_score15b3)
        and initial_score15b3 > 0

        else np.nan
    )

    record15b3["Final_Score_Degradation_pct"] = (

        100 * (
            final_score15b3 - best_score15b3
        ) / best_score15b3

        if np.isfinite(best_score15b3)
        and best_score15b3 > 0

        else np.nan
    )

    checkpoint_records15b3.append(
        record15b3
    )

checkpoint_audit15b3 = pd.DataFrame(
    checkpoint_records15b3
)

reduced_audit15b3 = checkpoint_audit15b3.loc[

    checkpoint_audit15b3["Data_Level"].isin(
        REDUCED_LEVELS15b3
    )

].copy()

assert len(reduced_audit15b3) == 20

print("\nCHECKPOINT SELECTION AUDIT")
print("-" * 75)

display(checkpoint_audit15b3)

# ----------------------------------------------------------------------------
# 5. Quantify convergence and epoch-zero selection
# ----------------------------------------------------------------------------

convergence_summary15b3 = (

    checkpoint_audit15b3

    .groupby(
        ["Data_Level", "Model"],
        sort=False
    )

    .agg(

        Runs=("Seed", "count"),

        Epoch_Zero_Runs=(
            "Epoch_Zero_Selected", "sum"
        ),

        Median_Best_Epoch=(
            "Best_Epoch", "median"
        ),

        Mean_Best_Epoch=(
            "Best_Epoch", "mean"
        ),

        Mean_Final_Epoch=(
            "Final_Epoch", "mean"
        ),

        Mean_Score_Improvement_pct=(
            "Score_Improvement_pct", "mean"
        ),

        Mean_Best_Trained_Improvement_pct=(
            "Best_Trained_Improvement_pct", "mean"
        ),

        Mean_Final_Degradation_pct=(
            "Final_Score_Degradation_pct", "mean"
        )

    )

    .reset_index()
)

convergence_summary15b3[
    "Epoch_Zero_Rate_pct"
] = (

    100

    * convergence_summary15b3["Epoch_Zero_Runs"]

    / convergence_summary15b3["Runs"]
)

print("\nCONVERGENCE SUMMARY")
print("-" * 75)

display(convergence_summary15b3)

epoch_zero15b3 = reduced_audit15b3.loc[
    reduced_audit15b3["Epoch_Zero_Selected"]
].copy()

print("\nEPOCH-ZERO CONFIGURATIONS")
print("-" * 75)

display(epoch_zero15b3)

# ----------------------------------------------------------------------------
# 6. Examine training loss versus validation deterioration
# ----------------------------------------------------------------------------

loss_records15b3 = []

for configuration15b3, group15b3 in (

    history15b3.groupby(keys15b3)

):

    group15b3 = group15b3.sort_values("Epoch")

    trained15b3 = group15b3.loc[
        group15b3["Epoch"].gt(0)
    ]

    if trained15b3.empty:

        continue

    first15b3 = trained15b3.iloc[0]
    final15b3 = trained15b3.iloc[-1]

    record15b3 = dict(
        zip(keys15b3, configuration15b3)
    )

    record15b3["Model"] = (

        "Matched_NN"

        if record15b3["Lambda_Bio"] == 0

        else "BIMLv3"
    )

    for metric15b3 in [

        "Data_Loss",
        "Biological_Loss",
        "Temporal_MAE",
        "Geo_MAE",
        "Validation_Score"

    ]:

        if metric15b3 not in trained15b3.columns:

            continue

        start15b3 = float(
            first15b3[metric15b3]
        )

        end15b3 = float(
            final15b3[metric15b3]
        )

        record15b3[
            f"{metric15b3}_First"
        ] = start15b3

        record15b3[
            f"{metric15b3}_Final"
        ] = end15b3

        record15b3[
            f"{metric15b3}_Change_pct"
        ] = (

            100 * (end15b3 - start15b3)
            / abs(start15b3)

            if np.isfinite(start15b3)
            and abs(start15b3) > 1e-12

            else np.nan
        )

    data_change15b3 = record15b3.get(
        "Data_Loss_Change_pct",
        np.nan
    )

    score_change15b3 = record15b3.get(
        "Validation_Score_Change_pct",
        np.nan
    )

    record15b3["Overfitting_Signal"] = (

        bool(
            data_change15b3 < 0
            and score_change15b3 > 0
        )

        if np.isfinite(data_change15b3)
        and np.isfinite(score_change15b3)

        else np.nan
    )

    loss_records15b3.append(
        record15b3
    )

loss_audit15b3 = pd.DataFrame(
    loss_records15b3
)

print("\nTRAINING LOSS AND VALIDATION DETERIORATION")
print("-" * 75)

display(loss_audit15b3)

# ----------------------------------------------------------------------------
# 7. Compare matched initializations and checkpoint outcomes
# ----------------------------------------------------------------------------

paired_records15b3 = []

for (level15b3, seed15b3), group15b3 in (

    checkpoint_audit15b3.groupby(
        ["Data_Level", "Seed"]
    )

):

    nn15b3 = group15b3.loc[
        group15b3["Lambda_Bio"].eq(0)
    ]

    biml15b3 = group15b3.loc[
        group15b3["Lambda_Bio"].eq(10)
    ]

    if len(nn15b3) != 1 or len(biml15b3) != 1:

        continue

    nn15b3 = nn15b3.iloc[0]
    biml15b3 = biml15b3.iloc[0]

    initial_available15b3 = (

        np.isfinite(nn15b3["Initial_Score"])

        and np.isfinite(biml15b3["Initial_Score"])
    )

    paired_records15b3.append({

        "Data_Level": level15b3,

        "Seed": seed15b3,

        "NN_Best_Epoch":
            nn15b3["Best_Epoch"],

        "BIML_Best_Epoch":
            biml15b3["Best_Epoch"],

        "NN_Initial_Score":
            nn15b3["Initial_Score"],

        "BIML_Initial_Score":
            biml15b3["Initial_Score"],

        "Initial_Scores_Match": (

            np.isclose(

                nn15b3["Initial_Score"],

                biml15b3["Initial_Score"],

                rtol=1e-5,

                atol=1e-6
            )

            if initial_available15b3

            else np.nan
        ),

        "Both_Selected_Epoch_Zero": (

            nn15b3["Best_Epoch"] == 0

            and biml15b3["Best_Epoch"] == 0
        ),

        "NN_Selected_Score":
            nn15b3["Selected_Score"],

        "BIML_Selected_Score":
            biml15b3["Selected_Score"],

        "BIML_Score_Improvement_pct": (

            100 * (

                nn15b3["Selected_Score"]

                - biml15b3["Selected_Score"]

            ) / nn15b3["Selected_Score"]

            if np.isfinite(
                nn15b3["Selected_Score"]
            )

            and nn15b3["Selected_Score"] > 0

            else np.nan
        )
    })

paired_convergence15b3 = pd.DataFrame(
    paired_records15b3
)

print("\nMATCHED OPTIMIZATION COMPARISON")
print("-" * 75)

display(paired_convergence15b3)

# ----------------------------------------------------------------------------
# 8. Visualize validation convergence for every reduced-data run
# ----------------------------------------------------------------------------

fig15b3, axes15b3 = plt.subplots(

    2, 5,

    figsize=(20, 8),

    sharey="row"
)

for row15b3, level15b3 in enumerate(
    REDUCED_LEVELS15b3
):

    for col15b3, seed15b3 in enumerate(
        range(42, 47)
    ):

        ax15b3 = axes15b3[
            row15b3, col15b3
        ]

        for weight15b3, label15b3, color15b3 in [

            (0, "Matched NN", "tab:blue"),

            (10, "BIMLv3", "tab:orange")

        ]:

            curve15b3 = history15b3.loc[

                history15b3["Data_Level"].eq(
                    level15b3
                )

                & history15b3["Seed"].eq(
                    seed15b3
                )

                & history15b3["Lambda_Bio"].eq(
                    weight15b3
                )

            ].sort_values("Epoch")

            ax15b3.plot(

                curve15b3["Epoch"],

                curve15b3["Validation_Score"],

                color=color15b3,

                linewidth=1.5,

                label=label15b3
            )

            chosen15b3 = checkpoint_audit15b3.loc[

                checkpoint_audit15b3[
                    "Data_Level"
                ].eq(level15b3)

                & checkpoint_audit15b3[
                    "Seed"
                ].eq(seed15b3)

                & checkpoint_audit15b3[
                    "Lambda_Bio"
                ].eq(weight15b3)

            ]

            if len(chosen15b3) == 1:

                chosen15b3 = chosen15b3.iloc[0]

                if np.isfinite(
                    chosen15b3["Selected_Score"]
                ):

                    ax15b3.scatter(

                        chosen15b3["Best_Epoch"],

                        chosen15b3["Selected_Score"],

                        color=color15b3,

                        marker="*",

                        s=130,

                        zorder=5
                    )

        ax15b3.set_title(
            f"{level15b3} | Seed {seed15b3}"
        )

        ax15b3.set_xlabel("Epoch")
        ax15b3.grid(alpha=0.25)

        if col15b3 == 0:

            ax15b3.set_ylabel(
                "Validation score"
            )

axes15b3[0, 0].legend()

fig15b3.suptitle(

    "BIMLv3 — Reduced-data validation convergence",

    fontsize=16,

    fontweight="bold"
)

plt.tight_layout()

fig15b3.savefig(

    OUTPUT15b3 / "reduced_data_convergence.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()
plt.close(fig15b3)

# ----------------------------------------------------------------------------
# 9. Visualize epoch-zero selection and selected training duration
# ----------------------------------------------------------------------------

fig15b3, axes15b3 = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

for model15b3, color15b3, offset15b3 in [

    ("Matched_NN", "tab:blue", -0.18),

    ("BIMLv3", "tab:orange", 0.18)

]:

    model_results15b3 = (

        convergence_summary15b3.loc[

            convergence_summary15b3[
                "Model"
            ].eq(model15b3)

        ]

        .set_index("Data_Level")

        .reindex(LEVELS15b3)
    )

    x15b3 = np.arange(len(LEVELS15b3))

    axes15b3[0].bar(

        x15b3 + offset15b3,

        model_results15b3[
            "Epoch_Zero_Rate_pct"
        ],

        width=0.36,

        color=color15b3,

        label=model15b3
    )

    axes15b3[1].bar(

        x15b3 + offset15b3,

        model_results15b3[
            "Mean_Best_Epoch"
        ],

        width=0.36,

        color=color15b3,

        label=model15b3
    )

axes15b3[0].set_title(
    "Initial checkpoint selection"
)

axes15b3[0].set_ylabel(
    "Epoch-zero selection rate (%)"
)

axes15b3[0].set_ylim(0, 100)

axes15b3[1].set_title(
    "Selected training duration"
)

axes15b3[1].set_ylabel(
    "Mean best epoch"
)

for ax15b3 in axes15b3:

    ax15b3.set_xticks(
        np.arange(len(LEVELS15b3))
    )

    ax15b3.set_xticklabels(
        ["35 countries", "18 countries", "9 countries"]
    )

    ax15b3.grid(axis="y", alpha=0.25)
    ax15b3.legend()

plt.tight_layout()

fig15b3.savefig(

    OUTPUT15b3 / "checkpoint_selection.png",

    dpi=300,

    bbox_inches="tight"
)

plt.show()
plt.close(fig15b3)

# ----------------------------------------------------------------------------
# 10. Experimental integrity checks
# ----------------------------------------------------------------------------

expected_reduced15b3 = {

    (level, seed, weight)

    for level in REDUCED_LEVELS15b3

    for seed in range(42, 47)

    for weight in [0, 10]
}

observed_reduced15b3 = set(

    reduced_audit15b3[
        keys15b3
    ].itertuples(index=False, name=None)
)

checks15b3 = {

    "Twenty reduced-data configurations":

        len(reduced_audit15b3) == 20,

    "Expected configurations recovered":

        observed_reduced15b3
        == expected_reduced15b3,

    "No duplicate checkpoint records":

        not checkpoint_audit15b3.duplicated(
            keys15b3
        ).any(),

    "Seven epoch-zero configurations":

        len(epoch_zero15b3) == 7,

    "Three NN epoch-zero configurations":

        epoch_zero15b3["Model"]
        .eq("Matched_NN").sum() == 3,

    "Four BIML epoch-zero configurations":

        epoch_zero15b3["Model"]
        .eq("BIMLv3").sum() == 4,

    "Valid selected epoch ranges":

        (
            checkpoint_audit15b3["Best_Epoch"]
            <= checkpoint_audit15b3["Final_Epoch"]
        ).all(),

    "Finite recorded validation scores":

        np.isfinite(
            history15b3["Validation_Score"]
        ).all(),

    "All reduced selected checkpoints in history":

        reduced_audit15b3[
            "Selected_History_Available"
        ].all()
}

audit15b3 = pd.DataFrame([

    {
        "Validation": name,

        "Status": "PASS" if result else "FAIL"
    }

    for name, result in checks15b3.items()
])

print("\nCONVERGENCE INTEGRITY AUDIT")
print("-" * 75)

display(audit15b3)

# ----------------------------------------------------------------------------
# 11. Save diagnostic evidence
# ----------------------------------------------------------------------------

outputs15b3 = {

    "checkpoint_audit":
        checkpoint_audit15b3,

    "convergence_summary":
        convergence_summary15b3,

    "epoch_zero_configurations":
        epoch_zero15b3,

    "training_loss_audit":
        loss_audit15b3,

    "paired_convergence":
        paired_convergence15b3,

    "convergence_integrity_audit":
        audit15b3
}

for name15b3, frame15b3 in outputs15b3.items():

    frame15b3.to_csv(

        OUTPUT15b3 / f"{name15b3}.csv",

        index=False
    )

# ----------------------------------------------------------------------------
# 12. Final diagnostic summary
# ----------------------------------------------------------------------------

print("\n" + "=" * 75)
print("CELL 15B.3 SUMMARY")
print("=" * 75)

print(
    "Configurations recovered :",
    len(checkpoint_audit15b3)
)

print(
    "Reduced-data runs        :",
    len(reduced_audit15b3)
)

print(
    "Epoch-zero selections    :",
    len(epoch_zero15b3)
)

print(
    "Epoch-zero rate          :",
    f"{100 * len(epoch_zero15b3) / 20:.2f}%"
)

print(
    "Initial histories present:",
    int(
        reduced_audit15b3[
            "Initial_History_Available"
        ].sum()
    ),
    "/ 20"
)

if "Overfitting_Signal" in loss_audit15b3:

    reduced_loss15b3 = loss_audit15b3.loc[

        loss_audit15b3["Data_Level"].isin(
            REDUCED_LEVELS15b3
        )
    ]

    print(

        "Overfitting signals      :",

        int(
            reduced_loss15b3[
                "Overfitting_Signal"
            ].eq(True).sum()
        ),

        "/",

        int(
            reduced_loss15b3[
                "Overfitting_Signal"
            ].notna().sum()
        )
    )

print("New training runs        : 0")
print("Model architecture       : Unchanged")
print("Biological equations     : Unchanged")
print("Previous checkpoints     : Preserved")
print("External test evaluated  : No")

print(

    "Checks passed            :",

    f"{sum(bool(v) for v in checks15b3.values())}"
    f"/{len(checks15b3)}"
)

print("Diagnostic CSV files     : 6")
print("Diagnostic figures       : 2")
print("Results directory        :", OUTPUT15b3)

if all(checks15b3.values()):

    print("CELL 15B.3              : COMPLETED")

else:

    print("CELL 15B.3              : REVIEW REQUIRED")

print("=" * 75)