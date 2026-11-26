from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    app_name: str = "bettafish-backend"
    model_checkpoint_path: str = "models/betta_hrnet_w32_v4.pt"
    mfld_checkpoint_path: str = "training/runs/mfld_best.pt"  # only used by the comparison tab; the tab is disabled if the file is absent
    detector_checkpoint_path: str = "models/betta_detector.pt"
    detector_enabled: bool = True
    detector_conf_threshold: float = 0.10
    detector_iou_threshold: float = 0.70
    detector_padding_frac: float = 0.15
    use_flip_tta: bool = True
    device: str = "cpu"  # set to "cuda" on the training/inference GPU box
    cors_origins: list[str] = ["http://localhost:5173"]  # bettafish-frontend (Vite dev server)

    class Config:
        env_file = ".env"


settings = Settings()
