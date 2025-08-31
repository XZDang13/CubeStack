import gymnasium

gymnasium.register(
    id="CubeStack-v0",
    entry_point=f"{__name__}.cube_stack_env:CubeStackEnv"
)