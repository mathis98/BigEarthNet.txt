use std assert
use std log

def "generate tiff-indexes" [
  dirs: list<path>
  outdir: path
  --workers: int
]: nothing -> nothing {
  let num_dirs = ($dirs | length)

  assert greater $num_dirs 0
  # without tuning took around 1d on pluto
  # but with the environment flags set is was more around 1h:30min
  $dirs
    | tee {
      # there seems to be an odd bug with par-each and it might
      # reach the end of the iterator before it has actually consumed the
      # input. I assume that par-each "consumes" the input to distribute the
      # work but then looses skips ahead.
      to text | tqdm --total $num_dirs --null --unit directory
    }
    | par-each --threads $workers {
      |dir|
      let out_name = $"($outdir)/tindex-($dir | path parse | get stem).parquet"
      # I am not at all sure if the GDAL_NUM_THREADS actually does something.
      with-env {GDAL_DISABLE_READDIR_ON_OPEN: "1", GDAL_NUM_THREADS: "6"} {
        let opts = [
          '-overwrite'
          '-src_srs_name'
          'epsg'
          '-src_srs_format'
          'EPSG'
          '-recursive'
          '--quiet'
        ]
          ^gdaltindex ...$opts $out_name $dir 
      }
      print $"processed: ($dir)"
    } | null
  print "May still be processing last items from loop."
  print "Wait until the function has returned!"
}

# Given a `src-dir` WITH subdirectories, spawn upto N (`--workers`)
# opinionated `gdaltindex -recursive` workers
# to process the subdirectories independently from one another.
# The result will be a geoparquet file that contains the EPSG code, BBOX,
# and basename for each TIFF file.
# Afterwards, the joined, ordered result is stored under `target-path`.
export def main [
  --src-dir: path # Directory with GeoTIFF files to 
  --target-path: path # Directory where the resulting parquet files will be stored
  --workers: int # Fix number of parallel `gdaltindex` workers.
] {
  assert ($src_dir | path exists) $"($src_dir) does not exists!"
  mkdir $target_path

  let $t = if ($workers | is-empty) {(sys cpu | length) // 2} else {$workers}
  log info $"Using ($t) workers for conversion."

  log info "Searching for directories"
  let dirs = ls $src_dir | where type == "dir" | get name

  log info $"Found ($dirs | length) directories that will be searched for TIFF files."

  generate tiff-indexes $dirs $target_path --workers=($t)
  log info "Finished writing individual geoparquets"
}

