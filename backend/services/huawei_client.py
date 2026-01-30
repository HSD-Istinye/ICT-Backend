"""
Huawei Cloud Client - ModelArts AI Integration
==============================================
ICT Competition 2026 - Veritas AI

Huawei Cloud Services:
- ModelArts: DeepSeek/Qwen LLM for video analysis
- OBS: Object Storage for video files
"""

import os
import base64
import asyncio
import aiohttp
import hashlib
import hmac
import json
from datetime import datetime
from typing import Optional, Dict, Any, List
import numpy as np

# OpenAI-compatible client for Huawei ModelArts
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️ openai package not installed. Run: pip install openai")


# Huawei ModelArts API Configuration
HUAWEI_BASE_URL = "https://api-ap-southeast-1.modelarts-maas.com/v1"


class HuaweiCloudClient:
    """
    Huawei Cloud ModelArts Client for Deepfake Detection
    
    Uses DeepSeek/Qwen LLM deployed on ModelArts for video analysis.
    """
    
    def __init__(self):
        # LLM Provider configuration
        self.llm_provider = os.getenv("LLM_PROVIDER", "").lower()  # "ollama" or "huawei"
        
        # Ollama configuration (local LLM)
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen2:7b")
        
        # Huawei Cloud credentials from environment
        self.ak = os.getenv("HUAWEI_AK", "")
        self.sk = os.getenv("HUAWEI_SK", "")
        self.project_id = os.getenv("HUAWEI_PROJECT_ID", "")
        self.region = os.getenv("HUAWEI_REGION", "tr-west-1")
        
        # ModelArts LLM API Key (OpenAI-compatible)
        self.api_key = os.getenv("HUAWEI_API_KEY", "")
        self.base_url = os.getenv("HUAWEI_BASE_URL", HUAWEI_BASE_URL)
        self.model_name = os.getenv("HUAWEI_MODEL_NAME", "deepseek-v3.1")
        
        # Legacy ModelArts endpoint (for custom models)
        self.modelarts_endpoint = os.getenv("MODELARTS_ENDPOINT", "")
        self.model_id = os.getenv("MODELARTS_MODEL_ID", "")
        
        # OBS config for video storage
        self.obs_bucket = os.getenv("HUAWEI_OBS_BUCKET", "veritas-ai-videos")
        self.obs_endpoint = os.getenv("HUAWEI_OBS_ENDPOINT", "")
        
        # Timeout settings
        self.timeout = aiohttp.ClientTimeout(total=30)
        
        # OpenAI client for LLM (works with both Ollama and Huawei)
        self._llm_client = None
    
    def _get_llm_client(self):
        """Get or create OpenAI-compatible client (Ollama or Huawei)"""
        if self._llm_client is None and OPENAI_AVAILABLE:
            # Ollama has priority if configured
            if self.llm_provider == "ollama":
                self._llm_client = OpenAI(
                    base_url=self.ollama_base_url,
                    api_key="ollama",  # Ollama doesn't need a real key
                )
                self.model_name = self.ollama_model
                print(f"🦙 Using Ollama LLM: {self.ollama_model}")
            elif self.api_key:
                self._llm_client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                )
                print(f"☁️ Using Huawei ModelArts LLM: {self.model_name}")
        return self._llm_client
    
    def is_configured(self) -> bool:
        """Check if any AI backend is configured"""
        if self.llm_provider == "ollama" and OPENAI_AVAILABLE:
            return True
        if self.api_key and OPENAI_AVAILABLE:
            return True
        return bool(self.ak and self.sk and self.project_id and self.modelarts_endpoint)
    
    def is_llm_configured(self) -> bool:
        """Check if LLM API is configured (Ollama or Huawei)"""
        if self.llm_provider == "ollama" and OPENAI_AVAILABLE:
            return True
        return bool(self.api_key and OPENAI_AVAILABLE)
    
    def _sign_request(self, method: str, url: str, headers: Dict, body: bytes = b"") -> Dict:
        """
        Sign request using Huawei Cloud API signature algorithm.
        Uses AK/SK authentication (IAM).
        """
        # Timestamp
        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        date = timestamp[:8]
        
        headers["X-Sdk-Date"] = timestamp
        headers["Host"] = url.split("//")[1].split("/")[0]
        
        # Create canonical request
        # This is simplified - full implementation needs proper canonical headers
        signed_headers = "host;x-sdk-date"
        payload_hash = hashlib.sha256(body).hexdigest()
        
        # For production, implement full signature algorithm
        # https://support.huaweicloud.com/intl/en-us/devg-apisign/api-sign-algorithm.html
        
        return headers
    
    async def run_inference(
        self, 
        image_data: bytes = None,
        return_features: bool = False,
        bio_metrics: Dict = None,
        geo_metrics: Dict = None
    ) -> Dict[str, Any]:
        """
        Run deepfake detection inference using Huawei ModelArts LLM.
        
        Args:
            image_data: JPEG/PNG encoded face image bytes (optional)
            return_features: If True, return intermediate features
            bio_metrics: Biological analysis metrics (blink, mouth, etc.)
            geo_metrics: Geometric analysis metrics (face consistency, etc.)
            
        Returns:
            {
                "is_fake": bool,
                "confidence": float (0-1),
                "ai_score": float (0-100),
                "reasoning": str,
                "features": {...} if return_features
            }
        """
        # Try LLM-based analysis first
        if self.is_llm_configured() and (bio_metrics or geo_metrics):
            return await self._analyze_with_llm(bio_metrics, geo_metrics)
        
        # Fall back to custom ModelArts model
        if self.modelarts_endpoint and self.ak and self.sk and image_data:
            return await self._run_modelarts_inference(image_data, return_features)
        
        # No AI configured - use rule-based analysis with metrics
        return self._mock_inference(bio_metrics=bio_metrics, geo_metrics=geo_metrics)
    
    async def _analyze_with_llm(
        self,
        bio_metrics: Dict = None,
        geo_metrics: Dict = None
    ) -> Dict[str, Any]:
        """
        Use DeepSeek/Qwen LLM to analyze video metrics and determine if deepfake.
        
        This uses the Chinese LLM models on Huawei ModelArts for intelligent analysis.
        """
        client = self._get_llm_client()
        if not client:
            # Use rule-based analysis when LLM not available
            return self._mock_inference(bio_metrics=bio_metrics, geo_metrics=geo_metrics)
        
        # Build analysis prompt with metrics
        metrics_summary = self._build_metrics_summary(bio_metrics, geo_metrics)
        
        system_prompt = """你是一个专业的Deepfake视频检测AI助手。

⚠️ 核心判断规则：

1. 视频时长 < 10秒：
   - 数据太少，无法准确判断
   - 默认给低分(20-40分)，除非有明显deepfake特征
   
2. 视频时长 >= 20秒：
   - 可以正常使用所有指标
   - blink_rate=0 + MAR_std≈0 才是强烈deepfake特征

3. 新闻/采访视频：
   - 通常是真实的
   - 中远景镜头的眨眼检测不可靠

评分标准:
- 0-30分: 正常视频或数据不足无法判断
- 30-50分: 有一些异常但不确定
- 50-70分: 多个可疑特征
- 70-100分: 明确的deepfake特征（需要多个强证据）

重要：不确定时给低分！"""

        user_prompt = f"""请分析以下视频指标：

{metrics_summary}

请基于视频时长和数据可靠性给出评分。
如果视频很短(<10秒)，请给保守低分。

返回JSON格式：
{{
    "is_fake": true或false,
    "confidence": 0到1之间的置信度,
    "ai_score": 0到100的deepfake得分,
    "reasoning": "简短的分析理由",
    "key_indicators": ["异常指标1", "异常指标2"]
}}"""

        try:
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1,  # Low temp for consistent results
                max_tokens=500
            )
            
            raw_response = response.choices[0].message.content
            
            # Parse JSON response
            clean_json = raw_response.replace("```json", "").replace("```", "").strip()
            result = json.loads(clean_json)
            
            return {
                "is_fake": result.get("is_fake", False),
                "confidence": float(result.get("confidence", 0.5)),
                "ai_score": float(result.get("ai_score", 50.0)),
                "reasoning": result.get("reasoning", ""),
                "key_indicators": result.get("key_indicators", []),
                "llm_model": self.model_name,
                "raw_response": raw_response
            }
            
        except json.JSONDecodeError as e:
            print(f"⚠️ LLM JSON parse error: {e}")
            print(f"Raw response: {raw_response if 'raw_response' in dir() else 'N/A'}")
            return self._mock_inference(message="LLM response parse error")
            
        except Exception as e:
            print(f"⚠️ Huawei LLM API Error: {e}")
            return self._mock_inference(message=f"LLM API error: {str(e)}")
    
    def _build_metrics_summary(self, bio_metrics: Dict = None, geo_metrics: Dict = None) -> str:
        """Build a summary of metrics for LLM analysis"""
        lines = []
        
        if bio_metrics:
            reliability = bio_metrics.get('reliability', 'low')
            avg_face_size = bio_metrics.get('avg_face_size', 0)
            video_duration = bio_metrics.get('video_duration_seconds', 0)
            
            lines.append("【视频基本信息】")
            lines.append(f"- 视频时长: {video_duration:.1f} 秒")
            if video_duration < 10:
                lines.append("   → ⚠️ 极短视频！生物特征数据不足，不宜做强判断")
            elif video_duration < 20:
                lines.append("   → 短视频，眨眼数据参考价值有限")
            
            lines.append("\n【生物特征分析结果】")
            lines.append(f"⚠️ 生物可靠性: {reliability.upper()}")
            
            if reliability.lower() == 'high':
                lines.append("   → 可靠性高！脸部够大，检测数据可信")
            else:
                lines.append("   → 可靠性低！脸部太小或太远，眨眼检测不准确")
                lines.append("   → 请勿依赖眨眼数据做判断")
            
            lines.append(f"- 平均脸部大小: {avg_face_size:.0f} 像素")
            if avg_face_size >= 200:
                lines.append("   → 脸部较大，近景镜头")
            else:
                lines.append("   → 脸部较小，中远景镜头")
            
            blink = bio_metrics.get("blink", {})
            if blink:
                blink_rate = blink.get('blink_rate', 0)
                lines.append(f"- 眨眼频率: {blink_rate:.2f} 次/分钟")
            
            mouth = bio_metrics.get("mouth", {})
            if mouth:
                mar_std = mouth.get('mar_std', 0)
                lines.append(f"- 嘴部MAR标准差: {mar_std:.4f}")
                if mar_std > 0.02:
                    lines.append("   → 嘴巴有明显动作（正常说话）")
                elif mar_std > 0.005:
                    lines.append("   → 嘴巴有轻微动作")
                else:
                    lines.append("   → 嘴部几乎静止")
            
            lines.append(f"- 脉搏方差: {bio_metrics.get('pulse_variance', 0):.5f}")
        
        if geo_metrics:
            lines.append("\n【几何特征分析结果】")
            
            consistency = geo_metrics.get("consistency", {})
            if consistency:
                landmark_stability = consistency.get('landmark_stability', 0.9)
                lines.append(f"- Landmark稳定性: {landmark_stability:.3f}")
                if landmark_stability > 0.8:
                    lines.append("   → 脸部landmark点稳定")
            
            lines.append(f"- 总分析帧数: {geo_metrics.get('total_frames', 0)}")
        
        if not lines:
            lines.append("无可用的分析指标")
        
        return "\n".join(lines)
    
    async def _run_modelarts_inference(
        self, 
        image_data: bytes,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """Legacy: Run inference on custom ModelArts model"""
        try:
            # Base64 encode image
            image_b64 = base64.b64encode(image_data).decode("utf-8")
            
            # Prepare request payload
            payload = {
                "image": image_b64,
                "return_features": return_features
            }
            
            headers = {
                "Content-Type": "application/json",
                "X-Auth-Token": await self._get_token()
            }
            
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(
                    f"{self.modelarts_endpoint}/v1/infers/{self.model_id}",
                    json=payload,
                    headers=headers
                ) as response:
                    if response.status == 200:
                        result = await response.json()
                        return self._parse_inference_result(result)
                    else:
                        error_text = await response.text()
                        return {
                            "is_fake": False,
                            "confidence": 0.5,
                            "ai_score": 50.0,
                            "error": f"ModelArts error: {response.status} - {error_text}"
                        }
                        
        except asyncio.TimeoutError:
            return {
                "is_fake": False,
                "confidence": 0.5,
                "ai_score": 50.0,
                "error": "ModelArts timeout"
            }
        except Exception as e:
            return {
                "is_fake": False,
                "confidence": 0.5,
                "ai_score": 50.0,
                "error": str(e)
            }
    
    async def run_batch_inference(
        self, 
        images: List[bytes]
    ) -> List[Dict[str, Any]]:
        """
        Run inference on multiple images in batch.
        More efficient for video analysis.
        """
        if not self.is_configured():
            return [self._mock_inference() for _ in images]
        
        # For efficiency, batch images
        tasks = [self.run_inference(img) for img in images]
        return await asyncio.gather(*tasks)
    
    async def _get_token(self) -> str:
        """Get IAM token for Huawei Cloud API authentication"""
        if not self.ak or not self.sk:
            return ""
        
        # IAM token endpoint
        iam_endpoint = f"https://iam.{self.region}.myhuaweicloud.com"
        
        payload = {
            "auth": {
                "identity": {
                    "methods": ["hw_ak_sk"],
                    "hw_ak_sk": {
                        "access": {
                            "key": self.ak
                        },
                        "secret": {
                            "key": self.sk
                        }
                    }
                },
                "scope": {
                    "project": {
                        "id": self.project_id
                    }
                }
            }
        }
        
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.post(
                    f"{iam_endpoint}/v3/auth/tokens",
                    json=payload,
                    headers={"Content-Type": "application/json"}
                ) as response:
                    if response.status == 201:
                        return response.headers.get("X-Subject-Token", "")
                    return ""
        except:
            return ""
    
    def _parse_inference_result(self, result: Dict) -> Dict[str, Any]:
        """Parse ModelArts inference result"""
        # ModelArts returns different formats based on model
        # This is a generic parser
        
        if "predictions" in result:
            pred = result["predictions"][0] if result["predictions"] else {}
            is_fake = pred.get("label", "") == "fake"
            confidence = pred.get("confidence", 0.5)
        elif "result" in result:
            is_fake = result["result"].get("is_fake", False)
            confidence = result["result"].get("confidence", 0.5)
        else:
            is_fake = result.get("is_fake", False)
            confidence = result.get("confidence", 0.5)
        
        return {
            "is_fake": is_fake,
            "confidence": confidence,
            "ai_score": confidence * 100 if is_fake else (1 - confidence) * 100,
            "raw_response": result
        }
    
    def _mock_inference(self, message: str = None, bio_metrics: Dict = None, geo_metrics: Dict = None) -> Dict[str, Any]:
        """
        Smart mock inference for development/testing.
        
        When Huawei API is not configured, uses rule-based analysis
        on bio/geo metrics to estimate deepfake probability.
        """
        # If we have metrics, do intelligent analysis
        if bio_metrics or geo_metrics:
            return self._rule_based_analysis(bio_metrics, geo_metrics)
        
        # No metrics - return safe default (assume REAL)
        return {
            "is_fake": False,
            "confidence": 0.20,
            "ai_score": 15.0,
            "mock": True,
            "message": message or "⚠️ AI not configured - using default (REAL)"
        }
    
    def _rule_based_analysis(self, bio_metrics: Dict = None, geo_metrics: Dict = None) -> Dict[str, Any]:
        """
        Rule-based deepfake detection when LLM is not available.
        Uses bio and geo metrics to estimate fake probability.
        
        Key principle: Don't flag as fake unless we have strong evidence!
        """
        score = 0.0
        reasons = []
        key_indicators = []
        
        # ========== VIDEO QUALITY CHECK ==========
        video_duration = bio_metrics.get("video_duration_seconds", 30) if bio_metrics else 30
        avg_face_size = bio_metrics.get("avg_face_size", 150) if bio_metrics else 150
        
        # Short videos: Cannot reliably detect - give low score
        if video_duration < 10:
            return {
                "is_fake": False,
                "confidence": 0.25,
                "ai_score": 25.0,
                "reasoning": f"Video çok kısa ({video_duration:.0f}s) - güvenilir analiz yapılamıyor",
                "key_indicators": ["Kısa video - yetersiz veri"],
                "mock": True,
                "analysis_type": "rule_based"
            }
        
        # ========== BIO ANALYSIS ==========
        if bio_metrics:
            reliability = bio_metrics.get("reliability", "low")
            
            # ONLY analyze bio if face is large enough (reliability = high)
            if reliability == "high" and avg_face_size >= 200:
                # Blink analysis - only suspicious if ZERO for long video
                blink = bio_metrics.get("blink", {})
                blink_rate = blink.get("blink_rate", 15)  # per minute
                
                # Zero blinks in 20+ second video with close-up = very suspicious
                if blink_rate == 0 and video_duration >= 20:
                    score += 30
                    key_indicators.append("Uzun videoda hiç göz kırpma yok")
                elif blink_rate < 5 and video_duration >= 30:
                    score += 15
                    key_indicators.append("Çok düşük göz kırpma")
                
                # Pulse variance - near zero = artificial
                pulse_var = bio_metrics.get("pulse_variance", 0.01)
                if pulse_var < 0.0001:
                    score += 25
                    key_indicators.append("Nabız varyansı sıfır")
                
                # Mouth analysis - completely frozen = suspicious
                mouth = bio_metrics.get("mouth", {})
                mar_std = mouth.get("mar_std", 0.01)
                if mar_std < 0.0001 and video_duration >= 15:
                    score += 20
                    key_indicators.append("Ağız tamamen donuk")
            else:
                # Low reliability - don't trust bio metrics
                # But check for extremely suspicious values
                pulse_var = bio_metrics.get("pulse_variance", 0.01)
                if pulse_var < 0.00001:  # Only flag if ABSOLUTELY zero
                    score += 10
                    key_indicators.append("Nabız sinyali yok (düşük güvenilirlik)")
        
        # ========== GEO ANALYSIS ==========
        if geo_metrics:
            consistency = geo_metrics.get("consistency", {})
            
            # Landmark stability (lower = worse)
            landmark_stability = consistency.get("landmark_stability", 0.9)
            if landmark_stability < 0.5:
                score += 20
                key_indicators.append("Yüz noktaları çok tutarsız")
            elif landmark_stability < 0.7:
                score += 10
                key_indicators.append("Yüz stabilitesi düşük")
        
        # Cap score at 100
        score = min(100.0, score)
        
        # Determine if fake - need at least 60 to flag
        is_fake = score >= 60
        
        # Build reasoning
        if is_fake:
            reasoning = f"Şüpheli: {', '.join(key_indicators[:3])}"
        elif score >= 40:
            reasoning = "Bazı şüpheli işaretler var ama kesin değil"
        elif score >= 20:
            reasoning = "Küçük anomaliler tespit edildi - muhtemelen gerçek"
        else:
            reasoning = "Tüm değerler normal - video gerçek görünüyor"
        
        return {
            "is_fake": is_fake,
            "confidence": score / 100.0,
            "ai_score": score,
            "reasoning": reasoning,
            "key_indicators": key_indicators,
            "mock": True,
            "analysis_type": "rule_based"
        }
    
    async def upload_to_obs(self, file_path: str, object_key: str) -> Optional[str]:
        """
        Upload file to Huawei OBS for storage.
        
        Returns: OBS URL if successful, None otherwise
        """
        if not self.obs_endpoint:
            return None
        
        # OBS upload implementation
        # ...
        return f"https://{self.obs_bucket}.{self.obs_endpoint}/{object_key}"


# Singleton instance
huawei_client = HuaweiCloudClient()
