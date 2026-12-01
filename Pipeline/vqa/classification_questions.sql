.timer on

-- adjust if necessary
SET max_temp_directory_size = '1GB';

set
  variable clc_json = (
    select
      getenv ('DEVENV_ROOT') || '/vqa/hard_clc19.json'
  );

-- Similarity based on the CLC hierarchy, necessary for difficulty definition
create or replace temporary table similar_lbls_19 (
	lbl lbl_19_type not null,
	similar_lbl lbl_19_type not null,
	constraint lbl_not_identical_to_similar_lbl check (lbl <> similar_lbl),
	primary key (lbl, similar_lbl)
);

insert into similar_lbls_19 (
	with data as (
		select *
		from read_json(getvariable('clc_json'))
	), u as (
		unpivot data
		on *
		into name lbl value similar_lbls
	) select lbl, unnest(similar_lbls) as similar_lbl
	from u
	order by lbl, similar_lbl
);

with any_cte as (select * from similar_lbls_19) select * from non_zero_cte_check('similar_lbls_19 should not be empty!');

create or replace temporary table non_similar_lbls_19 (
	lbl lbl_19_type not null,
	non_similar_lbl lbl_19_type not null,
	constraint lbl_not_identical_to_non_similar_lbl check (lbl <> non_similar_lbl),
	primary key (lbl, non_similar_lbl)
);

-- Non-similar = all labels minus similar labels & itself
insert into non_similar_lbls_19 (
	with all_variants as (
		select distinct i1.lbl as lbl_left, i2.lbl as lbl_right
		from similar_lbls_19 i1, similar_lbls_19 i2
		where i1.lbl <> i2.lbl
	)
	select i1.lbl_left as lbl, i1.lbl_right as non_similar_lbl
	from all_variants i1
	where not exists (
		select 1
		from similar_lbls_19 sim
		where i1.lbl_left = sim.lbl and i1.lbl_right = sim.similar_lbl
	)
	order by all
);

with any_cte as (select * from non_similar_lbls_19) select * from non_zero_cte_check('non_similar_lbls_19 should not be empty!');

create or replace table out_classification_questions (
  patch_id text not null,
  lbl_19 lbl_19_type not null,
  answer text not null check (answer in ['yes', 'no']),
  difficulty text not null check (difficulty in ['easy', 'hard']),
  unique (patch_id, lbl_19)
);

COMMENT ON TABLE out_classification_questions IS 'This table contains presence-based questions and
answers for each land cover class for each patch. The difficulty for "no"-answered questions is based on
the presence of a similar class: iff, a similar class is present, the difficulty becomes hard
';

-- yes questions, all easy
with easy_yes_questions as (
  select
    patch_id,
    lbl_19
  from
    class_areas
)
insert into out_classification_questions (
  select
    patch_id,
    lbl_19,
    'yes' as answer,
    'easy' as difficulty
  from easy_yes_questions
);

-- no questions, hard: similar class is present
with
  patch_similar as (
    select
      patch_id,
      array_agg (distinct similar_lbl) as similar_lbls
    from
      class_areas ca join similar_lbls_19 sl
      on ca.lbl_19 = sl.lbl
    group by
      patch_id
  ),
  expanded_similars as (
    select
      patch_id,
      unnest (similar_lbls) as lbl_19
    from
      patch_similar
  )
insert into out_classification_questions (
  select
    patch_id,
    lbl_19,
    'no' as answer,
    'hard' as difficulty
  from
    expanded_similars e
  where
    not exists (
      select 1
      from class_areas ca
      where
        e.patch_id = ca.patch_id and
        e.lbl_19 = ca.lbl_19
    )
);

-- no questions, easy: no similar class is present
with
  patch_non_similar as (
    select
      patch_id,
      array_agg (distinct non_similar_lbl) as non_similar_lbls
    from
      class_areas ca join non_similar_lbls_19 nsl
      on ca.lbl_19 = nsl.lbl
    group by
      patch_id
  ),
  expanded_non_similars as (
    select
      patch_id,
      unnest (non_similar_lbls) as lbl_19
    from
      patch_non_similar
  )
insert into out_classification_questions (
  select
    patch_id,
    lbl_19,
    'no' as answer,
    'easy' as difficulty
  from
    expanded_non_similars e
  where
    not exists (
      select 1
      from out_classification_questions oca
      where
        e.patch_id = oca.patch_id and
        e.lbl_19 = oca.lbl_19
    )
);