use std assert
use std log

def "pueue submit" [cmd: string] {
  ^pueue add -- $cmd
}

def "generate polygons" [
  maps: list<path>
  target_dir: path
  --threads: int
  --submit-to-pueued
]: nothing -> nothing {
  let num_maps = ($maps | length)

  assert greater $num_maps 0
  log info "Polygonizing all reference maps."
  $maps
    | tee {
      to text | tqdm --total $num_maps --null --unit files
    }
    | par-each --threads $threads {
      |file|
      let out_name = $"($file | path parse | get stem).parquet"
      let opts = ['-overwrite' $file $"($target_dir)/($out_name)"]

      if not $submit_to_pueued {
        ^gdal_polygonize ...$opts
      } else {
        pueue submit $"gdal_polygonize ($opts | str join ' ')"
      }
    } | null
}

# Given a `src-dir`, find all files with the `.tif` extension
# and polygonize the first layer. The resulting vector data is
# stored as a `geoparquet` file with the same stem as the
# `.tif` file but with the `.parquet` extension.
# The created files are stored in the `target-dir`.
# Please keep in mind that creating many files in a single directory
# can lead to slow directory traversal.
export def main [
  --src-dir: path # Directory with GeoTIFF files
  --target-dir: path # Directory where the resulting parquet files will be stored
  --threads: int # Fix number of threads, will use number of threads by default!
  --submit-to-pueued # Optional: Submit jobs to pueue daemon.
] {
  assert ($src_dir | path exists) $"($src_dir) does not exists!"
  mkdir $target_dir

  let $t = if ($threads | is-empty) {(sys cpu | length) // 3} else {$threads}

  log info $"Number of threads used: ($t)"

  log info "Searching for reference maps"
  let maps = ^fd -e tif --absolute-path --base-directory $src_dir
    | lines

  generate polygons $maps $target_dir --threads=($t) --submit-to-pueued=($submit_to_pueued)
  log info "Finished writing polygons."
}

