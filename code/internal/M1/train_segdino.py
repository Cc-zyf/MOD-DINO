"""Training entrypoint with essential-only diagnostics; model/test code unchanged."""
import sys
from pathlib import Path

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'_simple_queue'))
    import engine
    import runtime_driver
    from speed_policy_20261030 import configure_logging
    from light_training_20261030 import install
    configure_logging()
    install(engine,runtime_driver)
    engine.main_train()
