def joint_loss12(
    output,
    batch,
    lambda_bio,
    loss_type,
    loss_scale=1.0
):

    raw_data_loss = predictive_loss12(
        output["predicted_change"],
        batch["target"],
        loss_type
    )

    data_loss = loss_scale * raw_data_loss

    biological = biological_loss08(
        output,
        batch
    )

    total_loss = (
        data_loss
        + lambda_bio * biological["loss"]
    )

    return {
        "total": total_loss,
        "data": data_loss,
        "biology": biological["loss"],
        "residual_x": biological["loss_x"],
        "residual_E": biological["loss_E"],
        "residual_Z": biological["loss_Z"]
    }
