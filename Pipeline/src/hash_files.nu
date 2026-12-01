# Find all files inside of `src-dir`
# that end with .<ext> and calculate their sha256 hash.
# Store the resulting CSV file under `result-file`.
# Note that the basenames of the files is used for the row!
# Duplicates will be overwritten!
def main [
  --src-dir: path
  --ext: string
  --result-file: path
]: nothing -> nothing {
  glob --no-dir $"($src_dir)/**/*.($ext)"
    | sort
    | par-each {
      |fp|
      {
        name: ($fp | path basename),
        sha256: (open --raw $fp | hash sha256)
      }
    }
    | to csv
    | save -f $result_file
}
