def get_normalized_batch11(indices, norm):

    original = get_batch08(indices)

    batch = dict(original)

    batch["static"] = (
        original["static"]
        - norm["static_mean"]
    ) / norm["static_std"]

    daily = (
        original["daily"]
        - norm["daily_mean"]
    ) / norm["daily_std"]

    batch["daily"] = torch.where(
        original["mask"].unsqueeze(-1),
        daily,
        torch.zeros_like(daily)
    )

    target_raw = (
        original["target_incidence"]
        - original["current_incidence"]
    )

    batch["target"] = (
        target_raw - norm["target_mean"]
    ) / norm["target_std"]

    return batch
