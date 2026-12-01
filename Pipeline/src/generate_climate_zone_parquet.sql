-- requires the grid file
SELECT current_setting('memory_limit') AS memlimit;
SET max_temp_directory_size = '0GB';

.timer on
load spatial;

drop type if exists climate_type cascade;

create type climate_type as enum(
  'Tropical, rainforest',
  'Tropical, monsoon',
  'Tropical, savannah',
  'Arid, desert, hot',
  'Arid, desert, cold',
  'Arid, steppe, hot',
  'Arid, steppe, cold',
  'Temperate, dry summer, hot summer',
  'Temperate, dry summer, warm summer',
  'Temperate, dry summer, cold summer',
  'Temperate, dry winter, hot summer',
  'Temperate, dry winter, warm summer',
  'Temperate, dry winter, cold summer',
  'Temperate, no dry season, hot summer',
  'Temperate, no dry season, warm summer',
  'Temperate, no dry season, cold summer',
  'Cold, dry summer, hot summer',
  'Cold, dry summer, warm summer',
  'Cold, dry summer, cold summer',
  'Cold, dry summer, very cold winter',
  'Cold, dry winter, hot summer',
  'Cold, dry winter, warm summer',
  'Cold, dry winter, cold summer',
  'Cold, dry winter, very cold winter',
  'Cold, no dry season, hot summer',
  'Cold, no dry season, warm summer',
  'Cold, no dry season, cold summer',
  'Cold, no dry season, very cold winter',
  'Polar, tundra',
  'Polar, frost'
);

create
or replace table dn_to_climate (
  dn integer,
  climate climate_type,
  primary key (dn, climate)
);

-- from legend.txt
insert into
  dn_to_climate
values
  (1, 'Tropical, rainforest'),
  (2, 'Tropical, monsoon'),
  (3, 'Tropical, savannah'),
  (4, 'Arid, desert, hot'),
  (5, 'Arid, desert, cold'),
  (6, 'Arid, steppe, hot'),
  (7, 'Arid, steppe, cold'),
  (8, 'Temperate, dry summer, hot summer'),
  (9, 'Temperate, dry summer, warm summer'),
  (10, 'Temperate, dry summer, cold summer'),
  (11, 'Temperate, dry winter, hot summer'),
  (12, 'Temperate, dry winter, warm summer'),
  (13, 'Temperate, dry winter, cold summer'),
  (14, 'Temperate, no dry season, hot summer'),
  (15, 'Temperate, no dry season, warm summer'),
  (16, 'Temperate, no dry season, cold summer'),
  (17, 'Cold, dry summer, hot summer'),
  (18, 'Cold, dry summer, warm summer'),
  (19, 'Cold, dry summer, cold summer'),
  (20, 'Cold, dry summer, very cold winter'),
  (21, 'Cold, dry winter, hot summer'),
  (22, 'Cold, dry winter, warm summer'),
  (23, 'Cold, dry winter, cold summer'),
  (24, 'Cold, dry winter, very cold winter'),
  (25, 'Cold, no dry season, hot summer'),
  (26, 'Cold, no dry season, warm summer'),
  (27, 'Cold, no dry season, cold summer'),
  (28, 'Cold, no dry season, very cold winter'),
  (29, 'Polar, tundra'),
  (30, 'Polar, frost');

set
  variable climate_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/geoparquets/koppen_geiger_0p00833333.parquet'
  );

create
or replace temporary table climate_zones (climate climate_type, geom geometry);

-- epsg code is 4326 since
-- the geoparquet file does not contain it in the kv metadata field.
-- Can be seen via `gdalinfo koppen_*.tif`
-- Using the predefined types from `init.db` to ensure that no incorrect
-- data is loaded and since that will be later used as well.
-- ----
-- There are around 687'055 climate zone polygons.
-- I ran one quick check with `st_coverageunion_agg(geom)` (~7.5min) and then
-- `unnest(st_dumps(geom))` to see if the polygonization step could've joined some
-- more polygons together. But I got the same result (687'055).
-- -> I should just always trust the results from GDAL, I guess :D
insert into
  climate_zones (
    select
      climate,
      geometry as geom
    from
      read_parquet (getvariable ('climate_file')) inp
      join dn_to_climate on inp.DN = dn_to_climate.dn
  );

set
  variable ben_grid_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/bigearthnet_grid.gpkg'
  );

create or replace view ben_grid as (
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32629')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32631')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32632')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32633')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32634')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32635')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32636')
);

-- Creating temporary table helped to improve statistics/throughput.
create
or replace temporary table ben_centroids_4326 as (
  -- Forcing xy is required to align it correctly with the koppen_geiger reference system
  -- and the current duckdb point interpretation:
  -- Verify by converting a sample to a geojson string and uploading it to an online viewer.
  -- https://github.com/duckdb/duckdb-spatial/blob/main/docs/functions.md#st_transform
  select
    patch_id,
    st_centroid (geom).st_transform ('epsg:' || epsg, 'epsg:4326', always_xy := true) as geom_centroid,
    st_x (geom_centroid) as longitude,
    st_y (geom_centroid) as latitude
  from
    ben_grid
  order by
    patch_id
);

-- Joining on the joined_climate_zones did NOT provide any real speed-up.

create
or replace temporary table patch_climate_zones (
  patch_id text,
  climate climate_type,
  longitude double,
  latitude double
);

insert into
  patch_climate_zones (
    select
      patch_id,
      climate,
      longitude,
      latitude
    from
      climate_zones
      join ben_centroids_4326 on st_intersects (climate_zones.geom, ben_centroids_4326.geom_centroid)
  );

select count(*) as directly_assigned_patches from patch_climate_zones;

create
  or replace temporary table climate_candidates as (
    with
      missing_patch_id as (
        select
          patch_id
        from
          ben_centroids_4326
        where
          patch_id not in (
            select
              patch_id
            from
              patch_climate_zones
          )
      ),
      missing_buffered_ben_centroids_4326 as (
        select
          patch_id,
          -- the 'magic number' of 0.8 was just iteratively searched
          -- to ensures that EACH of the unassigned patches has at least one candidate.
          geom_centroid,
          st_buffer (geom_centroid, 0.8, 8, 'cap_square', 'join_bevel', 1) as buffered_geom
        from
          ben_centroids_4326 join missing_patch_id using (patch_id)
      )
      select
        patch_id,
        climate,
        st_distance (
          st_transform(c.geom_centroid, 'EPSG:4326', 'EPSG:3035', always_xy := true),
          st_transform(climate_zones.geom, 'EPSG:4326', 'EPSG:3035', always_xy := true)
        ) as dist
      from
        missing_buffered_ben_centroids_4326 c
        join climate_zones on st_intersects (climate_zones.geom, c.buffered_geom)
  );

-- select patch_id, count(*) as climate_candidates_count from climate_candidates group by patch_id order by climate_candidates_count desc limit 10;
PRAGMA database_size;

-- Here, we reproject the data to use a projected european CRS
-- as the long-lat distances caused some weird looking examples.
-- This took around 10min on pluto!
create or replace temporary table closest_climates as (
  with
  closest_climates_ as (
    select patch_id, climate
    from climate_candidates
    qualify
      row_number() over (
        partition by patch_id order by dist asc
      ) = 1
  )
  select
    patch_id,
    climate,
    longitude,
    latitude
  from
    closest_climates_ join ben_centroids_4326 using (patch_id)
);

PRAGMA database_size;

with missing_patch_count as (
  select count(patch_id) as remaining
  from closest_climates
), matched_patch_count as (
  select count(patch_id) as matched
  from patch_climate_zones
), total as (
  select count(patch_id) as total
  from ben_centroids_4326
) select case
    when matched + remaining <> total then error('not all patches are assigned to a climate!')
  else
    'all patches can be assigned to one climate zone!'
  end as result
from missing_patch_count, matched_patch_count, total;

set threads = 1;


copy (
  select *
  from patch_climate_zones
  order by patch_id
) to '/tmp/patch_climate_zones.parquet' (format parquet, codec 'zstd');

.shell sha256sum '/tmp/patch_climate_zones.parquet' > /tmp/patch_climate_zones.out;

create or replace temporary table patch_climate_zones_hash as (
  select sha256
  from read_csv('/tmp/patch_climate_zones.out', header=false, columns={'sha256': varchar, 'file': varchar}, delim='  ')
);

select
  case
    when count(sha256) = 0 then '✅ reproduced the result from an earlier run'
    else error('Hashes differ! Previous hash was: 9b42966cdd8eb917b6993bdfbf86fb2c06df24023fa267b0b8fd97b33bdcd2b2' || ' current is: ' || first(sha256))
  end as result
  from patch_climate_zones_hash
  where sha256 <> '9b42966cdd8eb917b6993bdfbf86fb2c06df24023fa267b0b8fd97b33bdcd2b2';

copy (
  select * from patch_climate_zones_hash
) to '/tmp/patch_climate_zones.sha256' (HEADER false);


.shell mv /tmp/patch_climate_zones.parquet "$DEVENV_ROOT/data/"
.shell mv /tmp/patch_climate_zones.sha256 "$DEVENV_ROOT/hashes/"


copy (
  select *
  from closest_climates
  order by patch_id
) to '/tmp/patch_closest_climate_zones.parquet' (format parquet, codec 'zstd');

.shell sha256sum '/tmp/patch_closest_climate_zones.parquet' > /tmp/patch_closest_climate_zones.out

create or replace temporary table patch_closest_climate_zones_hash as (
  select sha256
  from read_csv('/tmp/patch_closest_climate_zones.out', header=false, columns={'sha256': varchar, 'file': varchar}, delim='  ')
);

select
  case
    when count(sha256) = 0 then '✅ reproduced the result from an earlier run'
    else error('Hashes differ! Previous hash was: 797ddd475ff482a5c833deb001f36f2e83e7b000b6f4327f5e959a9c724a55b2' || ' current is: ' || first(sha256))
  end as result
  from patch_closest_climate_zones_hash
  where sha256 <> '797ddd475ff482a5c833deb001f36f2e83e7b000b6f4327f5e959a9c724a55b2';

copy (
  select * from patch_closest_climate_zones_hash
) to '/tmp/patch_closest_climate_zones.sha256' (HEADER false);

.shell mv /tmp/patch_closest_climate_zones.parquet "$DEVENV_ROOT/data/"
.shell mv /tmp/patch_closest_climate_zones.sha256 "$DEVENV_ROOT/hashes/"

reset threads;

