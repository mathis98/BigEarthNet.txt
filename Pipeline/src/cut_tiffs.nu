use std assert
use std log

# Given a `source_tif` and a directory `cutout_tiffs_dir` that
# contains TIFF files, the script will extract the extent
# for each TIFF file found in `cutout_tiffs_dir` and "cut" out that
# region from the `source_tif`, while keeping the directory structure the same.
# By default `cubicspline` interpolation is used and the output TIFFs are resized
# to `120x120` pixels.
# The script will also enforce that the cutout TIFFs have parallel axis to the CRS.
# Remove the assertions if necessary.
# Will default to 50% of the available threads.
# 
# If the source is from BigEarthNet `Reference_Maps` it will remove the
# `_reference_map` suffix.
def main [
  source_tif: path
  cutout_tiffs_dir: path
  out_dir: path  
  --threads: int
  --file-suffix: string
  --interpolation-method: string = "cubicspline"
  --output-size: int = 120
]: nothing -> nothing {

  assert ($source_tif | path exists)

  mkdir $out_dir

  let cutout_tiffs = ^fd --type file --absolute-path --base-directory ($cutout_tiffs_dir | path expand) '\.tiff?' | lines
  let num_tiffs = ($cutout_tiffs | length)

  assert greater $num_tiffs 0
  log info $"Found ($num_tiffs) TIFFS whose extent will be used to extract a region."
  log info $"Parallel cutting from source TIFF: ($source_tif)."

  let $t = if ($threads | is-empty) {(sys cpu | length) // 2} else {$threads}

  $cutout_tiffs
    | tee {
      to text | tqdm --total $num_tiffs --null --unit files
    }
    | par-each --threads $t {
      |tiff_file|

      let tif_info = ^gdalinfo -json $tiff_file | from json

      let coords = $tif_info.cornerCoordinates
      let xmin = $coords.lowerLeft.0
      assert equal $xmin $coords.upperLeft.0 "Left points are not aligned!"

      let ymin = $coords.lowerLeft.1
      assert equal $ymin $coords.lowerRight.1 "Lower points are not aligned!"

      let xmax = $coords.lowerRight.0
      assert equal $xmax $coords.upperRight.0 "Right points are not aligned!"

      let ymax = $coords.upperLeft.1
      assert equal $ymax $coords.upperRight.1 "Top points are not aligned!"

      let epsg_str = $"EPSG:($tif_info.stac.'proj:epsg')"

      let rel_out_path = $tiff_file | path relative-to $cutout_tiffs_dir |  str replace "_reference_map" "" | str replace ".tif" $"($file_suffix).tif"
      let out_path  = $"($out_dir)/($rel_out_path)"
      let parent_dirs = ($out_path | path dirname)
      mkdir $parent_dirs

      let opts = [
        -of GTiff
        -wo CUTLINE_ALL_TOUCHED=TRUE
        -co COMPRESS=DEFLATE
        -co PREDICTOR=2
        -crop_to_cutline
        -te $xmin $ymin $xmax $ymax
        -te_srs $epsg_str
        -t_srs $epsg_str
        -r $interpolation_method
        -ts $output_size $output_size
        -overwrite
      ]
      
      gdalwarp ...$opts $source_tif $out_path
    }
  null
}


