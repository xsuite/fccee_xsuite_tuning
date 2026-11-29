import importlib.util
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('squeeze_scan',ROOT/'110_analyze_after_squeeze.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.INPUT=module.CLEAN_INPUT=Path(sys.argv[1])
module.OUTPUT_DIR=Path(sys.argv[2])
module.SHOW_PLOTS=False
module.main()
