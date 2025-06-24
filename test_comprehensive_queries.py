#!/usr/bin/env python3
"""
Comprehensive Query Testing for Populated Forensic RAG System
Tests various types of queries to validate system capabilities
"""

import asyncio
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.lightrag_integration.forensic_rag_pipeline import create_forensic_pipeline

class ForensicRAGTester:
    """Comprehensive tester for the forensic RAG system"""
    
    def __init__(self, working_dir: str = "./data/lightrag/prepopulated_forensic"):
        self.working_dir = working_dir
        self.pipeline = None
        self.test_results = []
        
    async def initialize(self):
        """Initialize the RAG pipeline"""
        print("🔧 Initializing Forensic RAG Pipeline...")
        self.pipeline = await create_forensic_pipeline(
            working_dir=self.working_dir,
            llm_model="gemma3:27b"
        )
        print("✅ Pipeline ready for testing\n")
        
    async def test_query_category(self, category_name: str, queries: List[str]) -> Dict[str, Any]:
        """Test a category of queries and return results"""
        print(f"🧪 Testing {category_name}")
        print("=" * 50)
        
        category_results = {
            "category": category_name,
            "total_queries": len(queries),
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_response_time": 0,
            "results": []
        }
        
        total_time = 0
        
        for i, query in enumerate(queries, 1):
            print(f"📝 Query {i}/{len(queries)}: {query[:60]}...")
            
            start_time = time.time()
            try:
                # Test with hybrid retrieval
                response = await self.pipeline.query_hybrid_retrieval(query)
                end_time = time.time()
                
                response_time = end_time - start_time
                total_time += response_time
                
                # Extract the actual response text from the dict
                actual_response = ""
                if isinstance(response, dict) and 'response' in response:
                    actual_response = response['response']
                elif isinstance(response, str):
                    actual_response = response
                
                if actual_response and len(actual_response) > 50:
                    print(f"   ✅ Success ({response_time:.1f}s) - {len(actual_response)} chars")
                    category_results["successful_queries"] += 1
                    
                    result = {
                        "query": query,
                        "success": True,
                        "response_time": response_time,
                        "response_length": len(actual_response),
                        "preview": actual_response[:200] + "..." if len(actual_response) > 200 else actual_response
                    }
                else:
                    print(f"   ❌ Failed - insufficient response")
                    category_results["failed_queries"] += 1
                    
                    result = {
                        "query": query,
                        "success": False,
                        "response_time": response_time,
                        "error": "Insufficient response length",
                        "debug_response_type": type(response).__name__,
                        "debug_response_keys": list(response.keys()) if isinstance(response, dict) else "N/A"
                    }
                    
                category_results["results"].append(result)
                
            except Exception as e:
                end_time = time.time()
                response_time = end_time - start_time
                
                print(f"   ❌ Error ({response_time:.1f}s): {str(e)[:100]}")
                category_results["failed_queries"] += 1
                
                result = {
                    "query": query,
                    "success": False,
                    "response_time": response_time,
                    "error": str(e)
                }
                category_results["results"].append(result)
        
        # Calculate average response time
        if len(queries) > 0:
            category_results["avg_response_time"] = total_time / len(queries)
        
        success_rate = (category_results["successful_queries"] / len(queries)) * 100
        print(f"\n📊 {category_name} Results:")
        print(f"   Success Rate: {success_rate:.1f}% ({category_results['successful_queries']}/{len(queries)})")
        print(f"   Avg Response Time: {category_results['avg_response_time']:.1f}s")
        print()
        
        return category_results
    
    async def run_comprehensive_tests(self) -> Dict[str, Any]:
        """Run all comprehensive tests"""
        print("🚀 Starting Comprehensive Forensic RAG Testing")
        print("=" * 60)
        print()
        
        # 1. Portuguese Risk Assessment Queries
        portuguese_risk_queries = [
            "Quais são os principais instrumentos de avaliação de risco em psiquiatria forense?",
            "Como funciona o HCR-20 na avaliação de risco de violência?",
            "Quais os fatores de risco para comportamento violento em pacientes psiquiátricos?",
            "Como avaliar o risco de reincidência criminal em pessoas com transtorno mental?",
            "Qual é a eficácia do PCL-R para predição de violência?"
        ]
        
        # 2. Brazilian Legal Context Queries  
        brazilian_legal_queries = [
            "Qual é o marco legal para perícia psiquiátrica no Brasil?",
            "Como avaliar a imputabilidade penal segundo o Código Penal brasileiro?",
            "Quais são os critérios do CFM para perícia psiquiátrica?",
            "O que são medidas de segurança no sistema penal brasileiro?",
            "Como funciona a avaliação de inimputabilidade no Brasil?"
        ]
        
        # 3. Clinical Assessment Queries
        clinical_assessment_queries = [
            "Como diagnosticar transtorno de personalidade antisocial em contexto forense?",
            "Quais são os critérios para avaliação de psicopatia?",
            "Como diferenciar simulação de doença mental genuína?",
            "Quais testes psicológicos são úteis em avaliação forense?",
            "Como avaliar competência para julgamento?"
        ]
        
        # 4. English Technical Queries
        english_technical_queries = [
            "What are the key components of the HCR-20 violence risk assessment?",
            "How reliable is the PCL-R for predicting violent behavior?",
            "What are the main differences between clinical and actuarial risk assessment?",
            "How do you assess malingering in forensic psychiatric evaluations?",
            "What factors influence criminal responsibility evaluations?"
        ]
        
        # 5. Complex Multi-topic Queries
        complex_queries = [
            "Compare diferentes instrumentos de avaliação de risco: HCR-20, VRAG e PCL-R",
            "Como integrar avaliação clínica com instrumentos estruturados em perícia?",
            "Qual o papel da neuropsicologia na avaliação de imputabilidade?",
            "How do cultural factors affect forensic psychiatric assessment?",
            "What are the ethical considerations in forensic psychiatric evaluations?"
        ]
        
        # Run all test categories
        test_categories = [
            ("Portuguese Risk Assessment", portuguese_risk_queries),
            ("Brazilian Legal Context", brazilian_legal_queries), 
            ("Clinical Assessment", clinical_assessment_queries),
            ("English Technical Queries", english_technical_queries),
            ("Complex Multi-topic", complex_queries)
        ]
        
        overall_results = {
            "test_session": {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "working_dir": self.working_dir,
                "total_categories": len(test_categories),
                "total_queries": sum(len(queries) for _, queries in test_categories)
            },
            "categories": [],
            "summary": {}
        }
        
        # Run each category
        for category_name, queries in test_categories:
            category_result = await self.test_query_category(category_name, queries)
            overall_results["categories"].append(category_result)
        
        # Calculate overall statistics
        total_successful = sum(cat["successful_queries"] for cat in overall_results["categories"])
        total_queries = overall_results["test_session"]["total_queries"]
        overall_success_rate = (total_successful / total_queries) * 100
        avg_response_time = sum(cat["avg_response_time"] for cat in overall_results["categories"]) / len(overall_results["categories"])
        
        overall_results["summary"] = {
            "overall_success_rate": overall_success_rate,
            "total_successful": total_successful,
            "total_failed": total_queries - total_successful,
            "avg_response_time": avg_response_time,
            "best_category": max(overall_results["categories"], key=lambda x: x["successful_queries"] / x["total_queries"]),
            "worst_category": min(overall_results["categories"], key=lambda x: x["successful_queries"] / x["total_queries"])
        }
        
        return overall_results
    
    def print_final_report(self, results: Dict[str, Any]):
        """Print comprehensive final report"""
        print("📋 COMPREHENSIVE TEST REPORT")
        print("=" * 60)
        
        # Overall statistics
        summary = results["summary"]
        print(f"🎯 Overall Success Rate: {summary['overall_success_rate']:.1f}%")
        print(f"✅ Successful Queries: {summary['total_successful']}")
        print(f"❌ Failed Queries: {summary['total_failed']}")
        print(f"⏱️ Average Response Time: {summary['avg_response_time']:.1f}s")
        print()
        
        # Category breakdown
        print("📊 Category Performance:")
        for category in results["categories"]:
            success_rate = (category["successful_queries"] / category["total_queries"]) * 100
            print(f"   {category['category']}: {success_rate:.1f}% ({category['successful_queries']}/{category['total_queries']})")
        print()
        
        # Best and worst categories
        best = summary["best_category"]
        worst = summary["worst_category"]
        best_rate = (best["successful_queries"] / best["total_queries"]) * 100
        worst_rate = (worst["successful_queries"] / worst["total_queries"]) * 100
        
        print(f"🏆 Best Category: {best['category']} ({best_rate:.1f}%)")
        print(f"⚠️ Needs Improvement: {worst['category']} ({worst_rate:.1f}%)")
        print()
        
        # System assessment
        if summary["overall_success_rate"] >= 80:
            print("🎉 EXCELLENT: System performing very well across all query types!")
        elif summary["overall_success_rate"] >= 60:
            print("✅ GOOD: System performing well with room for improvement!")
        elif summary["overall_success_rate"] >= 40:
            print("⚠️ MODERATE: System working but needs optimization!")
        else:
            print("❌ NEEDS WORK: System requires significant improvements!")
        
        print()
        print("💡 RECOMMENDATIONS:")
        
        if best_rate - worst_rate > 30:
            print("   - Focus on improving performance for weaker categories")
            print(f"   - Analyze why {best['category']} works better")
        
        if summary["avg_response_time"] > 60:
            print("   - Consider optimizing response time (currently > 60s)")
            print("   - Check GPU utilization and model efficiency")
        
        if summary["overall_success_rate"] < 80:
            print("   - Add more training data for weak areas")
            print("   - Review query processing pipeline")
            print("   - Consider fine-tuning prompt engineering")

async def main():
    """Main testing function"""
    try:
        # Initialize tester
        tester = ForensicRAGTester()
        await tester.initialize()
        
        # Run comprehensive tests
        results = await tester.run_comprehensive_tests()
        
        # Print final report
        tester.print_final_report(results)
        
        # Save results to file
        import json
        results_file = "comprehensive_test_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"📁 Detailed results saved to: {results_file}")
        
        return True
        
    except Exception as e:
        print(f"❌ Testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    
    if success:
        print("\n✅ Comprehensive testing completed successfully!")
    else:
        print("\n❌ Comprehensive testing failed!") 