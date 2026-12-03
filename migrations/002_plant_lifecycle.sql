BEGIN;

-- The host application owns public.plants. Its id and nursery_id are UUIDs.
CREATE TABLE public.plant_lifecycle_events (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    nursery_id uuid NOT NULL,
    plant_id uuid NOT NULL REFERENCES public.plants(id) ON DELETE RESTRICT,
    operation_id uuid NOT NULL,
    actor_id uuid NOT NULL,
    previous_stage text,
    new_stage text NOT NULL CHECK (new_stage ~ '^[a-z][a-z0-9_-]{0,63}$'),
    reason text NOT NULL CHECK (length(btrim(reason)) BETWEEN 1 AND 1000),
    evidence text CHECK (length(btrim(evidence)) BETWEEN 1 AND 2000),
    verification_status text NOT NULL DEFAULT 'unverified' CHECK (verification_status = 'unverified'),
    previous_position bigint,
    recorded_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (nursery_id, plant_id, operation_id)
);

CREATE INDEX plant_lifecycle_by_plant
    ON public.plant_lifecycle_events (nursery_id, plant_id, position DESC);

ALTER TABLE public.plant_lifecycle_events ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON public.plant_lifecycle_events FROM PUBLIC, anon, authenticated, service_role;

CREATE FUNCTION public.record_plant_lifecycle_event(
    p_nursery uuid, p_plant uuid, p_operation uuid, p_actor uuid,
    p_previous_position bigint, p_stage text, p_reason text, p_evidence text
)
RETURNS SETOF public.plant_lifecycle_events
LANGUAGE plpgsql SECURITY DEFINER SET search_path = ''
AS $$
DECLARE
    existing public.plant_lifecycle_events%ROWTYPE;
    latest public.plant_lifecycle_events%ROWTYPE;
BEGIN
    -- Serialize transitions for this plant and check its current nursery.
    PERFORM 1 FROM public.plants
    WHERE id = p_plant AND nursery_id = p_nursery
    FOR UPDATE;
    IF NOT FOUND THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant not found';
    END IF;

    SELECT * INTO existing FROM public.plant_lifecycle_events
    WHERE nursery_id = p_nursery AND plant_id = p_plant AND operation_id = p_operation;
    IF FOUND THEN
        IF ROW(existing.actor_id, existing.previous_position, existing.new_stage,
               existing.reason, existing.evidence)
           IS DISTINCT FROM ROW(p_actor, p_previous_position, p_stage, p_reason, p_evidence) THEN
            RAISE SQLSTATE 'PT409' USING MESSAGE = 'Operation ID is already in use';
        END IF;
        RETURN NEXT existing;
        RETURN;
    END IF;

    SELECT * INTO latest FROM public.plant_lifecycle_events
    WHERE nursery_id = p_nursery AND plant_id = p_plant
    ORDER BY position DESC LIMIT 1;
    IF latest.position IS DISTINCT FROM p_previous_position THEN
        RAISE SQLSTATE 'PT409' USING MESSAGE = 'Lifecycle history changed';
    END IF;
    IF latest.new_stage = p_stage THEN
        RAISE SQLSTATE 'PT409' USING MESSAGE = 'Plant already has this stage';
    END IF;

    RETURN QUERY
    INSERT INTO public.plant_lifecycle_events (
        nursery_id, plant_id, operation_id, actor_id, previous_stage, new_stage,
        reason, evidence, previous_position
    ) VALUES (
        p_nursery, p_plant, p_operation, p_actor, latest.new_stage, p_stage,
        p_reason, p_evidence, latest.position
    )
    RETURNING *;
END;
$$;

CREATE FUNCTION public.list_plant_lifecycle_events(
    p_nursery uuid, p_plant uuid, p_before bigint, p_limit integer
)
RETURNS SETOF public.plant_lifecycle_events
LANGUAGE plpgsql STABLE SECURITY DEFINER SET search_path = ''
AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM public.plants WHERE id = p_plant AND nursery_id = p_nursery) THEN
        RAISE SQLSTATE 'PT404' USING MESSAGE = 'Plant not found';
    END IF;
    RETURN QUERY
    SELECT * FROM public.plant_lifecycle_events
    WHERE nursery_id = p_nursery AND plant_id = p_plant
      AND (p_before IS NULL OR position < p_before)
    ORDER BY position DESC LIMIT least(greatest(p_limit, 1), 101);
END;
$$;

REVOKE ALL ON FUNCTION public.record_plant_lifecycle_event(uuid,uuid,uuid,uuid,bigint,text,text,text)
    FROM PUBLIC, anon, authenticated;
REVOKE ALL ON FUNCTION public.list_plant_lifecycle_events(uuid,uuid,bigint,integer)
    FROM PUBLIC, anon, authenticated;
GRANT EXECUTE ON FUNCTION public.record_plant_lifecycle_event(uuid,uuid,uuid,uuid,bigint,text,text,text)
    TO service_role;
GRANT EXECUTE ON FUNCTION public.list_plant_lifecycle_events(uuid,uuid,bigint,integer)
    TO service_role;

COMMIT;
