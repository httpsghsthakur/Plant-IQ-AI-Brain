import {
  QueryKey,
  useQuery,
  useQueryClient,
  type UseQueryOptions,
} from "@tanstack/react-query";

type UseAiQueryOptions<T> = Omit<
  UseQueryOptions<T, Error, T, QueryKey>,
  "queryKey" | "queryFn"
>;

export function useAiQuery<T>(
  queryKey: QueryKey,
  queryFn: () => Promise<T>,
  options: UseAiQueryOptions<T> = {}
) {
  return useQuery<T, Error>({
    queryKey,
    queryFn,
    retry: 1,
    refetchOnWindowFocus: false,
    ...options,
  });
}

export function useInvalidateAiQuery() {
  const queryClient = useQueryClient();

  return (queryKey?: QueryKey) => {
    if (!queryKey) {
      return queryClient.invalidateQueries();
    }

    return queryClient.invalidateQueries({ queryKey });
  };
}
