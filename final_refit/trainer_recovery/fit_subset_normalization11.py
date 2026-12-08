def fit_subset_normalization11(indices):

    batch = get_batch08(indices)

    static = batch["static"]
    daily = batch["daily"]
    mask = batch["mask"]

    # Recover original target-change units.

    target_raw = (
        batch["target_incidence"]
        - batch["current_incidence"]
    )

    # Static and daily tensors are already standardized
    # by Cell 08. Re-standardizing on the selected subset
    # algebraically replaces the original affine scaling.

    static_mean = static.mean(dim=0)

    static_std = static.std(
        dim=0,
        unbiased=False
    ).clamp_min(1e-6)

    valid_daily = daily[mask]

    daily_mean = valid_daily.mean(dim=0)

    daily_std = valid_daily.std(
        dim=0,
        unbiased=False
    ).clamp_min(1e-6)

    target_mean = target_raw.mean()

    target_std = target_raw.std(
        unbiased=False
    ).clamp_min(1e-6)

    return {
        "static_mean": static_mean,
        "static_std": static_std,
        "daily_mean": daily_mean,
        "daily_std": daily_std,
        "target_mean": target_mean,
        "target_std": target_std
    }
