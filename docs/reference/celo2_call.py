import optax
from celo2_optax import scale_by_celo2, load_checkpoint

# celo2
pretrained_params = load_checkpoint('./celo2')
scaled_lr_schedule = lambda step: mult_1d * lr_schedule(step)
optimizer = optax.multi_transform(
    transforms={
        'celo2': optax.chain(
            scale_by_celo2(pretrained_params, orthogonalize=True),
            optax.add_decayed_weights(weight_decay),
            optax.scale_by_learning_rate(lr_schedule),
        ),
        'adam': optax.adamw(scaled_lr_schedule, 0.9, 0.95, weight_decay=weight_decay)
    },
    # just an example, define param_labels function as per your task
    param_labels=lambda params: jax.tree.map_with_path(
        lambda path, val: 'adam' if val.ndim <= 1 or 'embed' in jax.tree_util.keystr(path) else 'celo2', params
    ),
)

# standard optax use after declaring optimizer
opt_state = optimizer.init(params)
updates, opt_state = optimizer.update(grads, opt_state, params)
params = optax.apply_updates(params, updates)
