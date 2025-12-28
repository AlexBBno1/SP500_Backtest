"""
Report generation for backtest results.

Generates CSV, Markdown, and HTML reports from backtest results.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
import pandas as pd
import json

from ..config import REPORTS_DIR, RESULTS_DIR


class ReportGenerator:
    """
    Generates various report formats from backtest results.
    """
    
    def __init__(
        self,
        output_dir: Optional[Path] = None,
        results_dir: Optional[Path] = None
    ):
        """
        Initialize report generator.
        
        Args:
            output_dir: Directory for report output
            results_dir: Directory for CSV results
        """
        self.output_dir = Path(output_dir) if output_dir else REPORTS_DIR
        self.results_dir = Path(results_dir) if results_dir else RESULTS_DIR
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    def save_results_csv(
        self,
        results: List[Dict[str, Any]],
        filename: str = "results.csv"
    ) -> Path:
        """
        Save results to CSV file.
        
        Args:
            results: List of result dictionaries
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        df = pd.DataFrame(results)
        output_path = self.results_dir / filename
        df.to_csv(output_path, index=False)
        return output_path
    
    def generate_summary_markdown(
        self,
        results: List[Dict[str, Any]],
        title: str = "Backtest Results Summary",
        filename: str = "summary.md"
    ) -> Path:
        """
        Generate Markdown summary report.
        
        Args:
            results: List of result dictionaries
            title: Report title
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        df = pd.DataFrame(results)
        
        # Build markdown content
        md = f"# {title}\n\n"
        md += f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n\n"
        
        # Summary statistics
        md += "## Summary Statistics\n\n"
        md += f"- **Total Strategies Tested**: {df['strategy_name'].nunique()}\n"
        md += f"- **Total Parameter Combinations**: {len(df)}\n"
        
        if 'period_type' in df.columns:
            is_results = df[df['period_type'] == 'in_sample']
            oos_results = df[df['period_type'] == 'out_of_sample']
            md += f"- **In-Sample Results**: {len(is_results)}\n"
            md += f"- **Out-of-Sample Results**: {len(oos_results)}\n"
        
        md += "\n"
        
        # Top performers by Sharpe ratio (OOS)
        if 'period_type' in df.columns:
            oos_df = df[df['period_type'] == 'out_of_sample']
        else:
            oos_df = df
        
        if len(oos_df) > 0:
            md += "## Top Performers (Out-of-Sample)\n\n"
            md += "### By Sharpe Ratio\n\n"
            
            top_sharpe = oos_df.nlargest(10, 'sharpe_ratio')[
                ['strategy_name', 'parameter_set', 'sharpe_ratio', 
                 'annualized_return', 'max_drawdown', 'num_trades']
            ]
            
            md += "| Strategy | Parameters | Sharpe | Ann. Return | Max DD | Trades |\n"
            md += "|----------|------------|--------|-------------|--------|--------|\n"
            
            for _, row in top_sharpe.iterrows():
                md += (
                    f"| {row['strategy_name']} | "
                    f"{self._truncate_params(row['parameter_set'])} | "
                    f"{row['sharpe_ratio']:.2f} | "
                    f"{row['annualized_return']:.1%} | "
                    f"{row['max_drawdown']:.1%} | "
                    f"{row['num_trades']} |\n"
                )
            
            md += "\n"
            
            # Best by return
            md += "### By Annualized Return\n\n"
            
            top_return = oos_df.nlargest(10, 'annualized_return')[
                ['strategy_name', 'parameter_set', 'annualized_return', 
                 'sharpe_ratio', 'max_drawdown', 'num_trades']
            ]
            
            md += "| Strategy | Parameters | Ann. Return | Sharpe | Max DD | Trades |\n"
            md += "|----------|------------|-------------|--------|--------|--------|\n"
            
            for _, row in top_return.iterrows():
                md += (
                    f"| {row['strategy_name']} | "
                    f"{self._truncate_params(row['parameter_set'])} | "
                    f"{row['annualized_return']:.1%} | "
                    f"{row['sharpe_ratio']:.2f} | "
                    f"{row['max_drawdown']:.1%} | "
                    f"{row['num_trades']} |\n"
                )
            
            md += "\n"
        
        # In-Sample vs Out-of-Sample comparison
        if 'period_type' in df.columns:
            md += "## In-Sample vs Out-of-Sample Comparison\n\n"
            
            # Pivot for comparison
            is_avg = df[df['period_type'] == 'in_sample'].groupby('strategy_name').agg({
                'sharpe_ratio': 'mean',
                'annualized_return': 'mean',
                'max_drawdown': 'mean',
            }).add_prefix('is_')
            
            oos_avg = df[df['period_type'] == 'out_of_sample'].groupby('strategy_name').agg({
                'sharpe_ratio': 'mean',
                'annualized_return': 'mean',
                'max_drawdown': 'mean',
            }).add_prefix('oos_')
            
            if len(is_avg) > 0 and len(oos_avg) > 0:
                comparison = is_avg.join(oos_avg)
                
                md += "| Strategy | IS Sharpe | OOS Sharpe | IS Return | OOS Return |\n"
                md += "|----------|-----------|------------|-----------|------------|\n"
                
                for strategy in comparison.index:
                    row = comparison.loc[strategy]
                    md += (
                        f"| {strategy} | "
                        f"{row['is_sharpe_ratio']:.2f} | "
                        f"{row['oos_sharpe_ratio']:.2f} | "
                        f"{row['is_annualized_return']:.1%} | "
                        f"{row['oos_annualized_return']:.1%} |\n"
                    )
                
                md += "\n"
        
        # Warnings section
        md += "## Notes and Warnings\n\n"
        md += "- All metrics calculated with risk-free rate = 0%\n"
        md += "- Transaction costs included in all calculations\n"
        md += "- Past performance does not guarantee future results\n"
        md += "- Be cautious of strategies with significantly better IS vs OOS performance\n"
        
        # Save file
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(md)
        
        return output_path
    
    def generate_html_report(
        self,
        results: List[Dict[str, Any]],
        title: str = "Backtest Results",
        filename: str = "report.html"
    ) -> Path:
        """
        Generate HTML report with styling.
        
        Args:
            results: List of result dictionaries
            title: Report title
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        df = pd.DataFrame(results)
        
        # HTML template
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --accent: #3b82f6;
            --positive: #22c55e;
            --negative: #ef4444;
            --border: #334155;
        }}
        
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', system-ui, sans-serif;
            background: var(--bg-color);
            color: var(--text-primary);
            line-height: 1.6;
            padding: 2rem;
        }}
        
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        
        header {{
            margin-bottom: 2rem;
            padding-bottom: 1rem;
            border-bottom: 1px solid var(--border);
        }}
        
        h1 {{
            font-size: 2rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }}
        
        .timestamp {{
            color: var(--text-secondary);
            font-size: 0.875rem;
        }}
        
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 2rem;
        }}
        
        .stat-card {{
            background: var(--card-bg);
            padding: 1.5rem;
            border-radius: 0.5rem;
            border: 1px solid var(--border);
        }}
        
        .stat-label {{
            color: var(--text-secondary);
            font-size: 0.875rem;
            margin-bottom: 0.25rem;
        }}
        
        .stat-value {{
            font-size: 1.5rem;
            font-weight: 600;
        }}
        
        .stat-value.positive {{ color: var(--positive); }}
        .stat-value.negative {{ color: var(--negative); }}
        
        section {{
            margin-bottom: 2rem;
        }}
        
        h2 {{
            font-size: 1.25rem;
            margin-bottom: 1rem;
            color: var(--accent);
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            background: var(--card-bg);
            border-radius: 0.5rem;
            overflow: hidden;
        }}
        
        th, td {{
            padding: 0.75rem 1rem;
            text-align: left;
            border-bottom: 1px solid var(--border);
        }}
        
        th {{
            background: rgba(59, 130, 246, 0.1);
            font-weight: 600;
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        
        tr:hover {{
            background: rgba(255, 255, 255, 0.02);
        }}
        
        .positive {{ color: var(--positive); }}
        .negative {{ color: var(--negative); }}
        
        .params {{
            font-family: 'Consolas', monospace;
            font-size: 0.75rem;
            color: var(--text-secondary);
        }}
        
        footer {{
            margin-top: 3rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border);
            color: var(--text-secondary);
            font-size: 0.875rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <div class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        </header>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-label">Total Combinations</div>
                <div class="stat-value">{len(df)}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Strategies Tested</div>
                <div class="stat-value">{df['strategy_name'].nunique()}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Best Sharpe (OOS)</div>
                <div class="stat-value positive">{df['sharpe_ratio'].max():.2f}</div>
            </div>
            <div class="stat-card">
                <div class="stat-label">Best Return (OOS)</div>
                <div class="stat-value positive">{df['annualized_return'].max():.1%}</div>
            </div>
        </div>
        
        <section>
            <h2>Top Performers by Sharpe Ratio</h2>
            {self._generate_table_html(df.nlargest(15, 'sharpe_ratio'))}
        </section>
        
        <footer>
            <p>⚠️ Past performance does not guarantee future results. Transaction costs included.</p>
            <p>Data source: SPY ETF (Yahoo Finance)</p>
        </footer>
    </div>
</body>
</html>
"""
        
        output_path = self.output_dir / filename
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)
        
        return output_path
    
    def _generate_table_html(self, df: pd.DataFrame) -> str:
        """Generate HTML table from DataFrame."""
        columns = ['strategy_name', 'parameter_set', 'sharpe_ratio', 
                   'annualized_return', 'max_drawdown', 'num_trades', 'win_rate']
        
        # Filter to available columns
        available_cols = [c for c in columns if c in df.columns]
        
        headers = {
            'strategy_name': 'Strategy',
            'parameter_set': 'Parameters',
            'sharpe_ratio': 'Sharpe',
            'annualized_return': 'Ann. Return',
            'max_drawdown': 'Max DD',
            'num_trades': 'Trades',
            'win_rate': 'Win Rate',
        }
        
        html = "<table>\n<thead>\n<tr>\n"
        for col in available_cols:
            html += f"<th>{headers.get(col, col)}</th>\n"
        html += "</tr>\n</thead>\n<tbody>\n"
        
        for _, row in df.iterrows():
            html += "<tr>\n"
            for col in available_cols:
                value = row[col]
                css_class = ""
                
                if col == 'parameter_set':
                    value = self._truncate_params(value)
                    css_class = "params"
                elif col in ['sharpe_ratio']:
                    css_class = "positive" if value > 0 else "negative"
                    value = f"{value:.2f}"
                elif col in ['annualized_return', 'win_rate']:
                    css_class = "positive" if value > 0 else "negative"
                    value = f"{value:.1%}"
                elif col == 'max_drawdown':
                    css_class = "negative"
                    value = f"{value:.1%}"
                
                html += f'<td class="{css_class}">{value}</td>\n'
            html += "</tr>\n"
        
        html += "</tbody>\n</table>"
        return html
    
    def _truncate_params(self, params: Any, max_len: int = 50) -> str:
        """Truncate parameter string for display."""
        params_str = str(params)
        if len(params_str) > max_len:
            return params_str[:max_len-3] + "..."
        return params_str
    
    def save_json_results(
        self,
        results: List[Dict[str, Any]],
        filename: str = "results.json"
    ) -> Path:
        """Save results as JSON for programmatic access."""
        output_path = self.results_dir / filename
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        return output_path


