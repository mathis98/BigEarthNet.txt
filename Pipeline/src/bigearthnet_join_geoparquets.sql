load spatial;

set
  variable files = (
    select
      list (file)
    from
      glob (
        getenv ('DEVENV_ROOT') || '/data/geoparquets/S2*.parquet'
      )
  );

select
  case
    when count() = 0 then error ('No parquet files found!')
    else '>0 number of parquet files found!'
  end as result
from
  (
    select
      getvariable ('files')
  );

-- select decode(value)
-- from parquet_kv_metadata(getvariable('files'));
create
or replace temporary table reference_maps as (
  with
    crs as (
      select
        parse_filename (file_name, trim_extension := true) as patch,
        (decode(value)::JSON).columns.geometry.crs.id.code as epsg_code
      from
        parquet_kv_metadata (getvariable ('files'))
      where
        key = 'geo' -- not interested in the arrow schema!
    ),
    geom_data as (
      select
        DN,
        geometry,
        parse_filename (filename, trim_extension := true) as patch
      from
        read_parquet (getvariable ('files'), filename := true)
    )
  select
    *
  from
    crs
    natural join geom_data
  order by
    epsg_code,
    patch
);

select
  case
    when count(distinct patch) = 0 then error ('reference_maps table is empty!')
    when count(distinct patch) <> 549488 then error (
      'reference_maps table does not have the expected length of 549,488'
    )
    else 'length-check passed'
  end as result
from
  reference_maps;

set
  threads = 1;

COPY (
  select
    *
  from
    reference_maps
  order by
    all
) to '/tmp/reference_maps.parquet' (format parquet, codec 'zstd');

reset threads;

.shell sha256sum '/tmp/reference_maps.parquet' > /tmp/reference_maps.out;

create temporary table reference_maps_hash as (
  select sha256
  from read_csv('/tmp/reference_maps.out', header=false, columns={'sha256': varchar, 'file': varchar}, delim='  ')
);

select
  case
    when count(sha256) = 0 then '✅ reproduced the result from an earlier run'
    else error('Hashes differ! Previous hash was: 5134802d067caab51d8a036a055eb806b161d48bb0a2996cb43adc7692b54d59\n' || 'current is: ' || first(sha256))
  end as result
  from reference_maps_hash
  where sha256 <> '5134802d067caab51d8a036a055eb806b161d48bb0a2996cb43adc7692b54d59';

copy (
  select * from reference_maps_hash
) to '/tmp/reference_maps.sha256' (HEADER false);

.shell mv '/tmp/reference_maps.parquet' "$DEVENV_ROOT/data/"
.shell mv '/tmp/reference_maps.sha256' "$DEVENV_ROOT/hashes/"
