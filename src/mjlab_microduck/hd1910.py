"""HD-1910 m6 actuator configuration shared by training and native replay."""

BAM_PARAMETERS = dict(
    motor_name="hd1910",
    model="m6",
    target_names_expr=(r"^(?!passive_).*",),
    kp_fw=5.0,
    vin_range=(7.1, 7.9),
    vin_drop_resistance_range=(0.0, 0.069),
    vin_min=6.5,
    # BAM samples the command delay in physics substeps (5 ms each).
    delay_min_lag=4,
    delay_max_lag=7,
)
