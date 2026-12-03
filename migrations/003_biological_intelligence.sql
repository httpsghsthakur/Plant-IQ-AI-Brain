BEGIN;

CREATE TABLE public.plant_observations (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    nursery_id uuid NOT NULL,
    plant_id uuid NOT NULL REFERENCES public.plants(id) ON DELETE RESTRICT,
    operation_id uuid NOT NULL,
    actor_id uuid NOT NULL,
    metric text NOT NULL CHECK (metric IN ('height_cm', 'stem_diameter_mm', 'inspection')),
    value double precision,
    uncertainty double precision CHECK (uncertainty >= 0 AND uncertainty < 'Infinity'::double precision),
    method text NOT NULL CHECK (length(btrim(method)) BETWEEN 1 AND 120),
    notes text CHECK (length(btrim(notes)) BETWEEN 1 AND 2000),
    observed_at timestamptz NOT NULL CHECK (isfinite(observed_at)),
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (nursery_id, plant_id, operation_id),
    CHECK ((metric = 'inspection' AND value IS NULL AND uncertainty IS NULL AND notes IS NOT NULL)
        OR (metric <> 'inspection' AND value IS NOT NULL AND value > 0 AND value < 'Infinity'::double precision)),
    CHECK (observed_at <= recorded_at)
);
CREATE INDEX plant_observations_by_metric
    ON public.plant_observations (nursery_id, plant_id, metric, observed_at DESC, position DESC);

CREATE TABLE public.plant_lineage_links (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    nursery_id uuid NOT NULL,
    plant_id uuid NOT NULL REFERENCES public.plants(id) ON DELETE RESTRICT,
    source_plant_id uuid NOT NULL REFERENCES public.plants(id) ON DELETE RESTRICT,
    operation_id uuid NOT NULL,
    actor_id uuid NOT NULL,
    relationship text NOT NULL CHECK (relationship IN ('mother', 'rootstock', 'scion')),
    evidence text NOT NULL CHECK (length(btrim(evidence)) BETWEEN 1 AND 2000),
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (plant_id <> source_plant_id),
    UNIQUE (nursery_id, plant_id, operation_id),
    UNIQUE (nursery_id, plant_id, relationship)
);
CREATE INDEX plant_lineage_by_plant ON public.plant_lineage_links (nursery_id, plant_id, position DESC);
CREATE INDEX plant_lineage_by_source ON public.plant_lineage_links (nursery_id, source_plant_id, position DESC);

ALTER TABLE public.plant_observations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.plant_lineage_links ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.plant_observations, public.plant_lineage_links FROM PUBLIC, anon, authenticated, service_role;

CREATE FUNCTION public.record_plant_observation(
    p_nursery uuid, p_plant uuid, p_operation uuid, p_actor uuid, p_metric text,
    p_value double precision, p_uncertainty double precision, p_method text,
    p_notes text, p_observed_at timestamptz
)
RETURNS SETOF public.plant_observations
LANGUAGE plpgsql SECURITY DEFINER SET search_path = ''
AS $$
DECLARE
    saved public.plant_observations%ROWTYPE;
BEGIN
    PERFORM 1 FROM public.plants WHERE id = p_plant AND nursery_id = p_nursery FOR UPDATE;
    IF NOT FOUND THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant not found';
    END IF;

    SELECT * INTO saved FROM public.plant_observations
    WHERE nursery_id = p_nursery AND plant_id = p_plant AND operation_id = p_operation;
    IF FOUND THEN
        IF ROW(saved.actor_id, saved.metric, saved.value, saved.uncertainty, saved.method, saved.notes, saved.observed_at)
            IS DISTINCT FROM ROW(p_actor, p_metric, p_value, p_uncertainty, p_method, p_notes, p_observed_at) THEN
            RAISE SQLSTATE 'PT409' USING MESSAGE = 'Operation ID is already in use';
        END IF;
        RETURN NEXT saved;
        RETURN;
    END IF;

    IF p_observed_at > statement_timestamp() THEN
        RAISE SQLSTATE 'PT422' USING MESSAGE = 'Observation cannot be in the future';
    END IF;
    RETURN QUERY
    INSERT INTO public.plant_observations (
        nursery_id, plant_id, operation_id, actor_id, metric, value, uncertainty, method, notes, observed_at
    ) VALUES (
        p_nursery, p_plant, p_operation, p_actor, p_metric, p_value, p_uncertainty, p_method, p_notes, p_observed_at
    ) RETURNING *;
END;
$$;

CREATE FUNCTION public.read_plant_twin(p_nursery uuid, p_plant uuid, p_as_of timestamptz)
RETURNS TABLE(snapshot jsonb)
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = ''
AS $$
DECLARE
    cutoff timestamptz := least(coalesce(p_as_of, statement_timestamp()), statement_timestamp());
BEGIN
    IF NOT EXISTS (SELECT 1 FROM public.plants WHERE nursery_id = p_nursery AND id = p_plant) THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant not found';
    END IF;
    RETURN QUERY
    SELECT jsonb_build_object(
        'as_of', cutoff,
        'lifecycle', (
            SELECT to_jsonb(e) FROM public.plant_lifecycle_events AS e
            WHERE e.nursery_id = p_nursery AND e.plant_id = p_plant AND e.recorded_at <= cutoff
            ORDER BY e.position DESC LIMIT 1
        ),
        'observations', (
            SELECT jsonb_object_agg(metrics.metric, series.entries)
            FROM (VALUES ('height_cm'), ('stem_diameter_mm'), ('inspection')) AS metrics(metric)
            CROSS JOIN LATERAL (
                SELECT coalesce(jsonb_agg(to_jsonb(recent) ORDER BY recent.observed_at DESC, recent.position DESC), '[]'::jsonb) AS entries
                FROM (
                    SELECT o.* FROM public.plant_observations AS o
                    WHERE o.nursery_id = p_nursery AND o.plant_id = p_plant AND o.metric = metrics.metric
                      AND o.observed_at <= cutoff AND o.recorded_at <= cutoff
                    ORDER BY o.observed_at DESC, o.position DESC LIMIT 26
                ) AS recent
            ) AS series
        )
    );
END;
$$;

CREATE FUNCTION public.record_plant_lineage(
    p_nursery uuid, p_plant uuid, p_source uuid, p_operation uuid, p_actor uuid, p_relationship text, p_evidence text
)
RETURNS SETOF public.plant_lineage_links
LANGUAGE plpgsql SECURITY DEFINER SET search_path = ''
AS $$
DECLARE
    saved public.plant_lineage_links%ROWTYPE;
    found_plants integer;
BEGIN
    -- Serialize graph writers in this nursery before checking reachability.
    PERFORM pg_advisory_xact_lock(hashtextextended('plantiq-lineage:' || p_nursery::text, 0));
    IF p_plant = p_source THEN
        RAISE SQLSTATE 'PT409' USING MESSAGE = 'Plant cannot be its own source';
    END IF;
    PERFORM 1 FROM public.plants
    WHERE nursery_id = p_nursery AND id IN (p_plant, p_source)
    ORDER BY id FOR SHARE;
    GET DIAGNOSTICS found_plants = ROW_COUNT;
    IF found_plants <> 2 THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant or source not found';
    END IF;

    SELECT * INTO saved FROM public.plant_lineage_links
    WHERE nursery_id = p_nursery AND plant_id = p_plant AND operation_id = p_operation;
    IF FOUND THEN
        IF ROW(saved.actor_id, saved.source_plant_id, saved.relationship, saved.evidence)
            IS DISTINCT FROM ROW(p_actor, p_source, p_relationship, p_evidence) THEN
            RAISE SQLSTATE 'PT409' USING MESSAGE = 'Operation ID is already in use';
        END IF;
        RETURN NEXT saved;
        RETURN;
    END IF;

    IF EXISTS (
        WITH RECURSIVE ancestors(id) AS (
            SELECT p_source
            UNION
            SELECT links.source_plant_id FROM public.plant_lineage_links AS links
            JOIN ancestors ON ancestors.id = links.plant_id
            WHERE links.nursery_id = p_nursery
        )
        SELECT 1 FROM ancestors WHERE id = p_plant
    ) THEN
        RAISE SQLSTATE 'PT409' USING MESSAGE = 'Lineage would contain a cycle';
    END IF;
    RETURN QUERY
    INSERT INTO public.plant_lineage_links (
        nursery_id, plant_id, source_plant_id, operation_id, actor_id, relationship, evidence
    ) VALUES (
        p_nursery, p_plant, p_source, p_operation, p_actor, p_relationship, p_evidence
    ) RETURNING *;
EXCEPTION WHEN unique_violation THEN
    RAISE SQLSTATE 'PT409' USING MESSAGE = 'This relationship already has a source';
END;
$$;

CREATE FUNCTION public.list_plant_lineage(
    p_nursery uuid, p_plant uuid, p_direction text, p_before bigint, p_limit integer
)
RETURNS SETOF public.plant_lineage_links
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = ''
AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM public.plants WHERE nursery_id = p_nursery AND id = p_plant) THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant not found';
    END IF;
    RETURN QUERY
    SELECT link.* FROM public.plant_lineage_links AS link
    JOIN public.plants AS child ON child.id = link.plant_id AND child.nursery_id = p_nursery
    JOIN public.plants AS source ON source.id = link.source_plant_id AND source.nursery_id = p_nursery
    WHERE link.nursery_id = p_nursery
      AND ((p_direction = 'sources' AND link.plant_id = p_plant)
        OR (p_direction = 'descendants' AND link.source_plant_id = p_plant))
      AND (p_before IS NULL OR link.position < p_before)
    ORDER BY link.position DESC LIMIT least(greatest(p_limit, 1), 101);
END;
$$;

CREATE FUNCTION public.prioritize_plant_inspections(p_nursery uuid, p_plants uuid[])
RETURNS TABLE(plant_id uuid, last_inspected_at timestamptz, observation_position bigint)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = ''
AS $$
    SELECT p.id, last_inspection.observed_at, last_inspection.position
    FROM public.plants AS p
    LEFT JOIN LATERAL (
        SELECT o.observed_at, o.position FROM public.plant_observations AS o
        WHERE o.nursery_id = p_nursery AND o.plant_id = p.id AND o.metric = 'inspection'
        ORDER BY o.observed_at DESC, o.position DESC LIMIT 1
    ) AS last_inspection ON true
    WHERE p.nursery_id = p_nursery AND cardinality(p_plants) BETWEEN 1 AND 100 AND p.id = ANY(p_plants)
    ORDER BY last_inspection.observed_at ASC NULLS FIRST, p.id
$$;

REVOKE ALL ON FUNCTION
    public.record_plant_observation(uuid,uuid,uuid,uuid,text,double precision,double precision,text,text,timestamptz),
    public.read_plant_twin(uuid,uuid,timestamptz),
    public.record_plant_lineage(uuid,uuid,uuid,uuid,uuid,text,text),
    public.list_plant_lineage(uuid,uuid,text,bigint,integer),
    public.prioritize_plant_inspections(uuid,uuid[])
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION
    public.record_plant_observation(uuid,uuid,uuid,uuid,text,double precision,double precision,text,text,timestamptz),
    public.read_plant_twin(uuid,uuid,timestamptz),
    public.record_plant_lineage(uuid,uuid,uuid,uuid,uuid,text,text),
    public.list_plant_lineage(uuid,uuid,text,bigint,integer),
    public.prioritize_plant_inspections(uuid,uuid[])
    TO service_role;

COMMIT;
