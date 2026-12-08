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
