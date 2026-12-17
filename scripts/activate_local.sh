# Source this file in Bash to use the tools installed on the project laptop.
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$project_dir/.venv-lab/bin/activate" ]]; then
    echo "The laptop environment is absent. See docs/reproduction.md for setup." >&2
    unset project_dir
    return 1
fi
source "$project_dir/.venv-lab/bin/activate"
export JAVA_HOME="$project_dir/.local-tools/jdk-21"
export PATH="$JAVA_HOME/bin:$project_dir/.local-tools/bin:$PATH"
export LD_LIBRARY_PATH="$project_dir/.local-tools/browser-lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PIPER_MODEL="$project_dir/.local-tools/voice/voice.onnx"
if [[ -x "$project_dir/.local-tools/bin/study-chromium" ]]; then
    export REPLAY_CHROMIUM="$project_dir/.local-tools/bin/study-chromium"
fi
unset project_dir
