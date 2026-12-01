load spatial;

set
  variable inp_parquets = (
    select
      getenv ('DEVENV_ROOT') || '/data/reference-maps-tindexes/*.parquet'
  );

create or replace
temporary table bigearthnet_grid (
  patch_id varchar primary key,
  epsg int not null check (epsg in [32629, 32631, 32632, 32633, 32634, 32635, 32636]),
  geom geometry check (st_isvalid (geom::geometry) and st_area(geom::geometry) == 1440000), -- st_srid(geom)
);

insert into bigearthnet_grid (
  select
    parse_filename (location).regexp_extract ('(.*)_reference_map.tif', 1) as patch_id,
    (epsg).regexp_extract ('EPSG:(.*)', 1)::int as EPSG,
    geometry as geom
  from
    read_parquet(getvariable('inp_parquets'))
);

select
  case
    when count(distinct patch_id) = 0 then error ('bigearthnet_grid table is empty!')
    when count(distinct patch_id) <> 549488 then error (
      'bigearthnet_grid table does not have the expected length of 549,488'
    )
    else 'length-check passed'
  end as result
from
  bigearthnet_grid;

set threads = 1;
copy (
  select *
  from bigearthnet_grid
  where epsg = 32629
  order by all
) to '/tmp/bigearthnet_grid_32629.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32631
  order by all
) to '/tmp/bigearthnet_grid_32631.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32632
  order by all
) to '/tmp/bigearthnet_grid_32632.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32633
  order by all
) to '/tmp/bigearthnet_grid_32633.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32634
  order by all
) to '/tmp/bigearthnet_grid_32634.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32635
  order by all
) to '/tmp/bigearthnet_grid_32635.parquet';
copy (
  select *
  from bigearthnet_grid
  where epsg = 32636
  order by all
) to '/tmp/bigearthnet_grid_32636.parquet';

reset threads;

-- ensure that previous run does not affect current run.
.shell rm -f '/tmp/bigearthnet_grid.gpkg';
-- current date is required to generate a stable output!
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -overwrite -f GPKG /tmp/bigearthnet_grid.gpkg '/tmp/bigearthnet_grid_32629.parquet' -nln 'EPSG:32629' -a_srs 'EPSG:32629';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32631.parquet' -nln 'EPSG:32631' -a_srs 'EPSG:32631';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32632.parquet' -nln 'EPSG:32632' -a_srs 'EPSG:32632';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32633.parquet' -nln 'EPSG:32633' -a_srs 'EPSG:32633';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32634.parquet' -nln 'EPSG:32634' -a_srs 'EPSG:32634';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32635.parquet' -nln 'EPSG:32635' -a_srs 'EPSG:32635';
.shell OGR_CURRENT_DATE="2025-01-01T00:00:00Z" ogr2ogr -update -f GPKG '/tmp/bigearthnet_grid.gpkg' '/tmp/bigearthnet_grid_32636.parquet' -nln 'EPSG:32636' -a_srs 'EPSG:32636';
.shell rm '/tmp/bigearthnet_grid*.parquet'
.shell sha256sum '/tmp/bigearthnet_grid.gpkg' > /tmp/bigearthnet_grid.out;

create or replace
temporary table bigearthnet_grid_hash as (
  select sha256
  from read_csv('/tmp/bigearthnet_grid.out', header=false, columns={'sha256': varchar, 'file': varchar}, delim='  ')
);

-- 
select
  case
    when count(sha256) = 0 then '✅ reproduced the result from an earlier run'
    else error('Hashes differ! Previous hash was: 469609eb10963a6d5758e1546c1d8c6c230f822211af3e5e6e21b2cc3c5b3bef ' || 'current is: ' || first(sha256))
  end as result
  from bigearthnet_grid_hash
  where sha256 <> '469609eb10963a6d5758e1546c1d8c6c230f822211af3e5e6e21b2cc3c5b3bef';

copy (
  select * from bigearthnet_grid_hash
) to '/tmp/bigearthnet_grid.sha256' (HEADER false);

.shell mv '/tmp/bigearthnet_grid.gpkg' "$DEVENV_ROOT/data/"
-- store the hashes inside of the hashes directory for future reference
.shell mv '/tmp/bigearthnet_grid.sha256' "$DEVENV_ROOT/hashes/"

