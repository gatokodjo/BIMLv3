def train_predictive_loss12(lambda_bio, loss_type, loss_scale):

    run_start = time.perf_counter()

    random.seed(SEED09)
    np.random.seed(SEED09)
    torch.manual_seed(SEED09)

    # Identical initialization for every configuration.

    model = BIMLv3ForecastNetwork(
        static_dim=len(STATIC_FEATURES08),
        daily_dim=len(DAILY_FEATURES08),
        hidden_dim=HIDDEN08
    ).to(
        device=DEVICE08,
        dtype=DTYPE08
    )

    model.load_state_dict(
        initial_checkpoint09["model_state_dict"]
    )

    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE09,
        weight_decay=WEIGHT_DECAY09
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=7,
        min_lr=1e-5
    )

    generator = torch.Generator(
        device="cpu"
    )

    generator.manual_seed(SEED09)

    # Identical epoch-zero evaluation.

    train_metrics, _ = evaluate_bimlv3_09(
        model, train_indices08
    )

    temporal_metrics, _ = evaluate_bimlv3_09(
        model, temporal_val_indices08
    )

    geo_metrics, _ = evaluate_bimlv3_09(
        model, geo_val_indices08
    )

    score = validation_score09(
        temporal_metrics,
        geo_metrics
    )

    best_score = score
    best_epoch = 0

    best_state = copy.deepcopy(
        model.state_dict()
    )

    no_improvement = 0
    updates = 0

    history = []

    def record_epoch(
        epoch,
        train_metrics,
        temporal_metrics,
        geo_metrics,
        score
    ):

        history.append({
            "Lambda_Bio": lambda_bio,
            "Epoch": epoch,

            "Train_Data_Loss":
                train_metrics["Data_Loss"],

            "Train_Bio_Loss":
                train_metrics["Biological_Loss"],

            "Train_MSE_Plus_Bio_Diagnostic":
                train_metrics["Data_Loss"]
                + lambda_bio
                * train_metrics["Biological_Loss"],

            "Train_MAE":
                train_metrics["MAE"],

            "Train_RMSE":
                train_metrics["RMSE"],

            "Temporal_MAE":
                temporal_metrics["MAE"],

            "Temporal_RMSE":
                temporal_metrics["RMSE"],

            "Temporal_Bio_Loss":
                temporal_metrics["Biological_Loss"],

            "Geo_MAE":
                geo_metrics["MAE"],

            "Geo_RMSE":
                geo_metrics["RMSE"],

            "Geo_Bio_Loss":
                geo_metrics["Biological_Loss"],

            "Validation_Score": score,

            "Learning_Rate":
                optimizer.param_groups[0]["lr"]
        })

    record_epoch(
        0,
        train_metrics,
        temporal_metrics,
        geo_metrics,
        score
    )

    print("\n" + "=" * 75)
    print(f"LOSS = {loss_type} | BIOLOGICAL WEIGHT = {lambda_bio:g}")
    print("=" * 75)

    print(
        f"{'Epoch':>5} "
        f"{'Data loss':>11} "
        f"{'Bio loss':>11} "
        f"{'Temp MAE':>10} "
        f"{'Geo MAE':>10} "
        f"{'Score':>10}"
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(
        1, MAX_EPOCHS09 + 1
    ):

        model.train()

        permutation = torch.randperm(
            len(train_indices08),
            generator=generator
        )

        shuffled_indices = train_indices08[
            permutation
        ]

        for start in range(
            0,
            len(shuffled_indices),
            BATCH_SIZE09
        ):

            indices = shuffled_indices[
                start:start + BATCH_SIZE09
            ]

            batch = get_batch08(indices)

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model(batch)

            losses = joint_loss12(output, batch, lambda_bio=lambda_bio, loss_type=loss_type, loss_scale=loss_scale)

            loss = losses["total"]

            if not torch.isfinite(loss):

                raise FloatingPointError(
                    f"Nonfinite loss: "
                    f"lambda={lambda_bio}, "
                    f"epoch={epoch}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRAD_CLIP09,
                error_if_nonfinite=True
            )

            optimizer.step()
            updates += 1

        # ----------------------------------------------------
        # Identical validation protocol
        # ----------------------------------------------------

        train_metrics, _ = evaluate_bimlv3_09(
            model, train_indices08
        )

        temporal_metrics, _ = evaluate_bimlv3_09(
            model, temporal_val_indices08
        )

        geo_metrics, _ = evaluate_bimlv3_09(
            model, geo_val_indices08
        )

        score = validation_score09(
            temporal_metrics,
            geo_metrics
        )

        assert np.isfinite(score)

        scheduler.step(score)

        record_epoch(
            epoch,
            train_metrics,
            temporal_metrics,
            geo_metrics,
            score
        )

        improved = (
            score < best_score - MIN_DELTA09
        )

        if improved:

            best_score = score
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            no_improvement = 0

        else:

            no_improvement += 1

        if (
            epoch <= 3
            or epoch % 5 == 0
            or improved
        ):

            marker = "*" if improved else ""

            print(
                f"{epoch:5d} "
                f"{train_metrics['Data_Loss']:11.6f} "
                f"{train_metrics['Biological_Loss']:11.6f} "
                f"{temporal_metrics['MAE']:10.4f} "
                f"{geo_metrics['MAE']:10.4f} "
                f"{score:10.6f} "
                f"{marker}",
                flush=True
            )

        if no_improvement >= PATIENCE09:

            print(
                f"Early stopping at epoch {epoch}"
            )

            break

    # --------------------------------------------------------
    # Restore selected checkpoint
    # --------------------------------------------------------

    model.load_state_dict(best_state)
    model.eval()

    last_epoch = epoch

    metric_records = []
    prediction_records = []

    for partition_name, indices in (
        evaluation_sets09.items()
    ):

        metrics, predictions = evaluate_bimlv3_09(
            model,
            indices
        )

        frame = development08.iloc[
            indices.numpy()
        ].copy()

        metric_records.append({
            "Model": (
                "Matched_NN"
                if lambda_bio == 0
                else "BIMLv3"
            ),

            "Lambda_Bio": lambda_bio,
            "Partition": partition_name,
            "Countries": frame["M49"].nunique(),
            "Best_Epoch": best_epoch,
            "Validation_Score": best_score,

            **metrics
        })

        prediction_frame = frame[
            [
                "Sample_ID",
                "M49",
                "Country",
                "Origin_Year",
                "Target_Year",
                "Incidence_t",
                "Target_Incidence"
            ]
        ].copy()

        prediction_frame["Lambda_Bio"] = lambda_bio

        prediction_frame["Model"] = (
            "Matched_NN"
            if lambda_bio == 0
            else "BIMLv3"
        )

        prediction_frame[
            "Evaluation_Partition"
        ] = partition_name

        prediction_frame[
            "Predicted_Incidence"
        ] = predictions

        prediction_frame["Error"] = (
            prediction_frame["Predicted_Incidence"]
            - prediction_frame["Target_Incidence"]
        )

        prediction_frame["Absolute_Error"] = (
            prediction_frame["Error"].abs()
        )

        prediction_frame["Squared_Error"] = (
            prediction_frame["Error"] ** 2
        )

        prediction_records.append(
            prediction_frame
        )

    # --------------------------------------------------------
    # Save selected model
    # --------------------------------------------------------

    checkpoint_path = (
        V3_LOSS_MODEL_DIR12 / f"bimlv3_{loss_type.lower()}_lambda_{lambda_bio:g}.pt"
    )

    torch.save(
        {
            "model_state_dict": best_state,
            "architecture": architecture_config08,
            "normalization": normalization08,
            "lambda_bio": lambda_bio,
            "epoch": best_epoch,
            "validation_score": best_score,
            "predictive_loss": loss_type,
            "predictive_loss_scale": loss_scale,
            "huber_delta": HUBER_DELTA12,
            "external_test_evaluated": False
        },
        checkpoint_path
    )

    elapsed = (
        time.perf_counter() - run_start
    )

    run_summary = {
        "Lambda_Bio": lambda_bio,
        "Best_Epoch": best_epoch,
        "Last_Epoch": last_epoch,
        "Validation_Score": best_score,
        "Optimizer_Updates": updates,
        "Training_Time_s": elapsed,
        "Source": "Cell 12B"
    }

    print(f"\nBest epoch : {best_epoch}")
    print(f"Best score : {best_score:.6f}")
    print(f"Time       : {elapsed:.2f} seconds")

    return (
        pd.DataFrame(metric_records),
        pd.DataFrame(history),
        pd.concat(
            prediction_records,
            ignore_index=True
        ),
        run_summary,
        checkpoint_path
    )
