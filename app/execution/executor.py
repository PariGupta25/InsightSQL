"""
Execution Engine Module.
Executes analytical SQL queries on the in-memory dataset using DuckDB.
Implements a controlled execution environment, metrics capture, and an automated
self-correcting retry loop with the Code Generator.
"""

import time
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from app.agents.code_generator import CodeGenerator

class ExecutionEngine:
    """Executes SQL against in-memory DataFrame via DuckDB with retry feedback."""

    @staticmethod
    def execute_sql(sql: str, df: pd.DataFrame) -> Tuple[bool, Optional[pd.DataFrame], Optional[str], float]:
        """
        Executes a SQL query against the given DataFrame registered as `churn_data`.
        Returns: (success, result_dataframe, error_message, elapsed_ms)
        """
        start_time = time.perf_counter()
        
        try:
            import duckdb
            
            # Create fresh in-memory connection
            conn = duckdb.connect(database=":memory:")
            # Register tables
            conn.register("churn_data", df)
            conn.register("df", df)
            
            # Execute query and convert to pandas
            res_df = conn.execute(sql).df()
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            conn.close()
            return True, res_df, None, elapsed_ms
            
        except Exception as e:
            elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return False, None, str(e), elapsed_ms

    @classmethod
    def execute_with_retry(
        cls,
        plan: Dict[str, Any],
        profile: Dict[str, Any],
        df: pd.DataFrame,
        max_retries: int = 3
    ) -> Dict[str, Any]:
        """
        Coordinates code generation and execution with an automatic retry loop.
        If SQL fails, passes error back to CodeGenerator to attempt repair.
        Limits to max_retries (default 3) to prevent infinite loops.
        """
        error_history: List[str] = []
        last_sql = ""
        
        for attempt in range(1, max_retries + 1):
            # Generate code (with error history if this is a retry)
            sql = CodeGenerator.generate_sql(
                plan=plan,
                profile=profile,
                error_history=error_history if attempt > 1 else None
            )
            last_sql = sql
            
            # Execute
            success, res_df, error_msg, elapsed_ms = cls.execute_sql(sql, df)
            
            if success and res_df is not None:
                return {
                    "status": "SUCCESS",
                    "executed_code": sql,
                    "result_df": res_df,
                    "execution_time_ms": elapsed_ms,
                    "row_count": len(res_df),
                    "attempts": attempt,
                    "error_history": error_history
                }
            else:
                error_entry = f"Attempt {attempt}: {error_msg}"
                error_history.append(error_entry)

        # All retries exhausted
        return {
            "status": "FAILED",
            "executed_code": last_sql,
            "result_df": pd.DataFrame(),
            "execution_time_ms": 0.0,
            "row_count": 0,
            "attempts": max_retries,
            "error_history": error_history,
            "error_message": error_history[-1] if error_history else "Execution failed."
        }
