
import {
  useState,
  useEffect,
  useCallback,
} from "react";

import { getApiError } from "../services/apiV2";

export default function useApi(fetchFunction) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [requestId, setRequestId] = useState(0);

  const refetch = useCallback(() => {
    setRequestId((previous) => previous + 1);
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    let active = true;

    async function loadData() {
      setLoading(true);
      setError(null);

      try {
        const result = await fetchFunction(
          controller.signal
        );

        if (active) {
          setData(result);
        }
      } catch (err) {
        if (
          active &&
          !controller.signal.aborted
        ) {
          setError(getApiError(err));
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    loadData();

    return () => {
      active = false;
      controller.abort();
    };
  }, [fetchFunction, requestId]);

  return {
    data,
    loading,
    error,
    refetch,
  };
}
