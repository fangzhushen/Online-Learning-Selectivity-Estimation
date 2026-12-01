#!/usr/bin/env bash
# Fetches the code of the baselines into baselines/repos/ and builds the QuickSel driver.
#
#   bash baselines/setup.sh                 NeuroCDF, MSCN, PtsHist and QuickSel
#   bash baselines/setup.sh --no-quicksel   without QuickSel (no Java needed)
#
# QuickSel needs git, a JDK 8 (java, javac) and Maven on the PATH. Its linear algebra
# library, jblas 1.2.4, loads libgfortran.so.3 at run time. If the system does not provide
# it, put a copy in some directory and set QUICKSEL_NATIVE_LIB_DIR to that directory
# before running this script.
set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPOS="$HERE/repos"
mkdir -p "$REPOS"

fetch() {  # name, url, commit
  if [ ! -d "$REPOS/$1/.git" ]; then
    git clone --quiet "$2" "$REPOS/$1"
  fi
  git -C "$REPOS/$1" checkout --quiet "$3"
  echo "setup.sh: $1 at $(git -C "$REPOS/$1" rev-parse --short HEAD)"
}

# NeuroCDF and the predicate-only MSCN model (Wu et al.)
fetch selectivity_generalization https://github.com/shoupzwu/selectivity_generalization.git 3105b3f4d935df7120428da9cdf81e6a4a215dd9
# PtsHist (Hu et al.)
fetch Selectivity https://github.com/huxiao2010/Selectivity.git 99b9233b68d1f971503ec246f6f173c157b06fdc

if [ "${1:-}" = "--no-quicksel" ]; then
  exit 0
fi

# QuickSel (Park et al.). The patch seeds the random generator of its sampler, which the
# released code leaves unseeded, so that a run can be repeated; it changes nothing else.
fetch quicksel https://github.com/illinoisdata/quicksel.git 3af47582ea3b997bc9b2939cf8d5fceb47f41ab9
QS="$REPOS/quicksel"
if git -C "$QS" apply --check "$HERE/quicksel/deterministic-sampling.patch" 2>/dev/null; then
  git -C "$QS" apply "$HERE/quicksel/deterministic-sampling.patch"
elif ! git -C "$QS" apply --reverse --check "$HERE/quicksel/deterministic-sampling.patch" 2>/dev/null; then
  echo "setup.sh: deterministic-sampling.patch does not apply to $QS" >&2
  exit 1
fi

BUILD="$HERE/quicksel/build"
mkdir -p "$BUILD/classes"
# MAVEN_FLAGS can hold extra options, e.g. "-o -Dmaven.repo.local=<dir>" for an offline build
if ! (cd "$QS" && mvn -B -ntp ${MAVEN_FLAGS:-} -DskipTests package dependency:build-classpath \
      -Dmdep.outputFile=target/classpath.txt) > "$BUILD/maven.log" 2>&1; then
  tail -n 30 "$BUILD/maven.log" >&2
  echo "setup.sh: the Maven build of QuickSel failed, see $BUILD/maven.log" >&2
  exit 1
fi
DEPS=$(cat "$QS/target/classpath.txt")
javac -encoding UTF-8 -cp "$QS/target/classes:$DEPS" -d "$BUILD/classes" "$HERE/quicksel/QuickSelStream.java"

{
  echo "JAVA=$(command -v java)"
  echo "NATIVE_LIB_DIR=${QUICKSEL_NATIVE_LIB_DIR:-}"
  echo "CLASSPATH=$BUILD/classes:$QS/target/classes:$DEPS"
} > "$BUILD/runtime.env"
echo "setup.sh: QuickSel driver built with $(java -version 2>&1 | head -n 1)"
