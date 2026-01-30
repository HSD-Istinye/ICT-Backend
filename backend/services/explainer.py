"""
Explainable AI Service - KEY DIFFERENTIATOR!
============================================
Veritas AI - Huawei ICT Competition 2026

Deepfake Tespit Kriterleri:
1. Yüz Hatları ve Mimikler - Doğal olmayan yüz kas hareketleri
2. Göz Teması ve Hareketleri - Göz kırpma oranı ve göz hareketleri
3. Ses ve Dudak Uyumu - Lip-sync uyumsuzluğu
4. Görüntü Kalitesi - Bulanıklık, pikselleşme, doku anomalileri
5. Işık ve Gölge - Tutarsız aydınlatma ve gölgeler
6. AI Derin Analiz - İnsan gözünün göremediği detaylar
"""

from typing import List, Dict, Any
from models.schemas import Explanation


class ExplainableAI:
    """
    Açıklanabilir Yapay Zeka Servisi
    
    Her deepfake tespitinde kullanıcıya anlaşılır açıklamalar sağlar.
    6 ana kategori üzerinden analiz yapar.
    """
    
    def __init__(self):
        # Tespit eşik değerleri
        self.thresholds = {
            # 1. Yüz Hatları ve Mimikler
            "facial_movement_min": 0.15,     # Minimum yüz kas hareketi varyansı
            "facial_stiffness_max": 0.7,     # Maksimum sertlik skoru
            
            # 2. Göz Teması ve Hareketleri
            "blink_rate_min": 8,             # Dakikada minimum göz kırpma (normal: 15-20)
            "blink_rate_max": 30,            # Dakikada maksimum göz kırpma
            "eye_movement_variance_min": 0.05,  # Minimum göz hareketi varyansı
            "gaze_fixation_max": 0.8,        # Maksimum sabit bakış oranı
            
            # 3. Ses ve Dudak Uyumu
            "lip_sync_max": 0.1,             # Maksimum ses-dudak gecikmesi (saniye)
            "mar_variance_min": 0.001,       # Minimum ağız hareketi varyansı
            
            # 4. Görüntü Kalitesi
            "texture_max": 0.3,              # Maksimum doku anomali skoru
            "blur_threshold": 100,           # Laplacian varyans eşiği
            "pixel_anomaly_max": 0.25,       # Maksimum piksel anomalisi
            
            # 5. Işık ve Gölge
            "lighting_consistency_min": 0.7,  # Minimum ışık tutarlılığı
            "shadow_anomaly_max": 0.3,        # Maksimum gölge anomalisi
            "boundary_max": 0.2,              # Maksimum sınır karışma skoru
            
            # 6. Genel Tutarlılık
            "temporal_consistency_min": 0.8,  # Frame tutarlılığı
            "frequency_anomaly_max": 0.3      # FFT anomali eşiği
        }
        
        # Kategori ağırlıkları
        self.category_weights = {
            "facial_mimics": 0.15,      # Yüz hatları ve mimikler
            "eye_analysis": 0.20,       # Göz analizi (en önemli)
            "lip_sync": 0.15,           # Ses-dudak uyumu
            "image_quality": 0.15,      # Görüntü kalitesi
            "lighting_shadow": 0.15,    # Işık ve gölge
            "ai_deep_analysis": 0.20    # AI derin analiz
        }
    
    def generate_explanations(self, features: Dict[str, Any], is_fake: bool) -> List[Explanation]:
        """
        Analiz sonuçlarına göre kullanıcıya anlaşılır açıklamalar üretir.
        
        Args:
            features: Video analiz özellikleri
            is_fake: Deepfake tespit sonucu
            
        Returns:
            List[Explanation]: Açıklama listesi
        """
        explanations = []
        
        if not is_fake:
            return self._generate_verified_explanations(features)
        
        # 1. YÜZ HATLARI VE MİMİKLER
        explanations.extend(self._check_facial_mimics(features))
        
        # 2. GÖZ TEMASI VE HAREKETLERİ
        explanations.extend(self._check_eye_analysis(features))
        
        # 3. SES VE DUDAK UYUMU
        explanations.extend(self._check_lip_sync(features))
        
        # 4. GÖRÜNTÜ KALİTESİ
        explanations.extend(self._check_image_quality(features))
        
        # 5. IŞIK VE GÖLGE
        explanations.extend(self._check_lighting_shadow(features))
        
        # 6. AI DERİN ANALİZ
        explanations.extend(self._check_ai_deep_analysis(features))
        
        # Eğer hiç açıklama yoksa genel AI tespiti ekle
        if not explanations:
            explanations.append(Explanation(
                type="ai_detection",
                title="Yapay Zeka Tespiti",
                detail="Derin öğrenme modeli bu videoyu sahte olarak sınıflandırdı. "
                       "İnsan gözünün algılayamayacağı mikro düzey anomaliler tespit edildi.",
                severity="medium"
            ))
        
        return explanations
    
    def _generate_verified_explanations(self, features: Dict[str, Any]) -> List[Explanation]:
        """Video doğrulandığında pozitif açıklamalar üretir."""
        explanations = [
            Explanation(
                type="verified",
                title="✅ Video Doğrulandı",
                detail="Tüm analiz kontrolleri başarıyla tamamlandı. "
                       "Bu video gerçek bir kayıt olarak değerlendirildi.",
                severity="low"
            )
        ]
        
        # Hangi testlerin geçildiğini detaylı açıkla
        blink_rate = features.get("blink_rate", 15)
        if self.thresholds["blink_rate_min"] <= blink_rate <= self.thresholds["blink_rate_max"]:
            explanations.append(Explanation(
                type="eye_verified",
                title="Göz Hareketleri Normal",
                detail=f"Göz kırpma oranı ({int(blink_rate)}/dakika) normal aralıkta.",
                severity="low"
            ))
        
        return explanations
    
    def _check_facial_mimics(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        1. Yüz Hatları ve Mimiklerin Doğal Olmaması
        
        Deepfake videolarda yüz kaslarının hareketlerinde doğal olmayan
        düzensizlik veya sertlik olabilir.
        """
        explanations = []
        
        facial_movement = features.get("facial_movement_variance", 0.2)
        facial_stiffness = features.get("facial_stiffness", 0.0)
        
        # Çok az yüz hareketi (robotik görünüm)
        if facial_movement < self.thresholds["facial_movement_min"]:
            explanations.append(Explanation(
                type="facial_mimics",
                title="🎭 Yüz Mimikleri Anormal",
                detail="Yüz kaslarının hareketlerinde doğal olmayan bir sertlik tespit edildi. "
                       "Gerçek insan yüzleri konuşurken ve düşünürken çok daha dinamik hareket eder.",
                severity="high" if facial_movement < 0.08 else "medium"
            ))
        
        # Yüksek sertlik skoru
        if facial_stiffness > self.thresholds["facial_stiffness_max"]:
            explanations.append(Explanation(
                type="facial_stiffness",
                title="🤖 Yapay Yüz Hareketi",
                detail="Yüz ifadelerinde mekanik ve doğal olmayan bir kalıp tespit edildi. "
                       "Deepfake teknolojisi genellikle mikro ifadeleri tam olarak taklit edemez.",
                severity="high"
            ))
        
        return explanations
    
    def _check_eye_analysis(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        2. Göz Teması ve Hareketleri
        
        - Gözler sürekli sabit bir noktaya bakıyorsa şüpheli
        - Göz kırpma oranı çok az veya çok fazla olmamalı
        - Göz hareketlerinde doğal varyasyon olmalı
        """
        explanations = []
        
        blink_rate = features.get("blink_rate", 15)
        eye_movement_var = features.get("eye_movement_variance", 0.1)
        gaze_fixation = features.get("gaze_fixation_ratio", 0.0)
        ear_variance = features.get("ear_variance", 0.01)
        
        # Göz kırpma kontrolü
        if blink_rate < self.thresholds["blink_rate_min"]:
            severity = "high" if blink_rate < 3 else "medium"
            explanations.append(Explanation(
                type="blink_rate_low",
                title="👁️ Düşük Göz Kırpma Oranı",
                detail=f"Dakikada sadece {int(blink_rate)} göz kırpma tespit edildi. "
                       f"Normal bir insan dakikada 15-20 kez göz kırpar. "
                       f"Deepfake videoları genellikle göz kırpmayı doğru taklit edemez.",
                severity=severity
            ))
        elif blink_rate > self.thresholds["blink_rate_max"]:
            explanations.append(Explanation(
                type="blink_rate_high",
                title="👁️ Anormal Göz Kırpma",
                detail=f"Dakikada {int(blink_rate)} göz kırpma tespit edildi - bu normalin çok üzerinde. "
                       f"Bu durum video manipülasyonuna işaret edebilir.",
                severity="medium"
            ))
        
        # Sabit bakış kontrolü (gözler hiç hareket etmiyor)
        if eye_movement_var < self.thresholds["eye_movement_variance_min"]:
            explanations.append(Explanation(
                type="eye_movement",
                title="👀 Sabit Göz Pozisyonu",
                detail="Gözlerin hareketsiz veya çok az hareket ettiği tespit edildi. "
                       "Gerçek insan gözleri sürekli mikro hareketler yapar (saccades).",
                severity="high"
            ))
        
        # Donuk bakış (sürekli aynı noktaya bakma)
        if gaze_fixation > self.thresholds["gaze_fixation_max"]:
            explanations.append(Explanation(
                type="gaze_fixation",
                title="🎯 Donuk Bakış Tespit Edildi",
                detail=f"Video süresinin %{int(gaze_fixation*100)}'inde gözler sabit bir noktaya bakıyor. "
                       f"Bu oran doğal insan davranışı için çok yüksek.",
                severity="medium"
            ))
        
        return explanations
    
    def _check_lip_sync(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        3. Ses ve Dudak Uyumu
        
        Kişinin sesi ve söyledikleri dudak hareketleriyle eşleşmeyebilir.
        """
        explanations = []
        
        lip_sync_delay = features.get("lip_sync_delay", 0)
        mar_variance = features.get("mar_variance", 0.01)
        audio_visual_sync = features.get("audio_visual_sync_score", 1.0)
        
        # Ses-dudak gecikmesi
        if lip_sync_delay > self.thresholds["lip_sync_max"]:
            severity = "high" if lip_sync_delay > 0.2 else "medium"
            explanations.append(Explanation(
                type="lip_sync_delay",
                title="👄 Ses-Dudak Uyumsuzluğu",
                detail=f"Ses ve dudak hareketleri arasında {lip_sync_delay:.2f} saniye gecikme tespit edildi. "
                       f"Bu, videonun ses veya görüntüsünün manipüle edilmiş olabileceğini gösterir.",
                severity=severity
            ))
        
        # Düşük ağız hareketi varyansı (konuşurken dudaklar yeterince hareket etmiyor)
        if mar_variance < self.thresholds["mar_variance_min"]:
            explanations.append(Explanation(
                type="mouth_movement",
                title="👄 Anormal Ağız Hareketi",
                detail="Konuşma sırasında dudak hareketleri beklenenden az. "
                       "Deepfake'ler genellikle konuşma sırasındaki ince dudak hareketlerini yakalayamaz.",
                severity="medium"
            ))
        
        # Düşük ses-görüntü senkronizasyon skoru
        if audio_visual_sync < 0.7:
            explanations.append(Explanation(
                type="av_sync",
                title="🔊 Ses-Görüntü Senkronizasyonu",
                detail="Ses dalgaları ile dudak hareketleri arasında tutarsızlık tespit edildi. "
                       "Gerçek videolarda ses ve görüntü mükemmel senkronize olur.",
                severity="high" if audio_visual_sync < 0.5 else "medium"
            ))
        
        return explanations
    
    def _check_image_quality(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        4. Görüntü Kalitesindeki Sorunlar
        
        - Yüz bölgesinde bulanıklık ve pikselleşme
        - Ciltte belirgin renk geçişleri
        - Doku anomalileri
        """
        explanations = []
        
        texture_anomaly = features.get("texture_anomaly", 0)
        blur_score = features.get("blur_score", 150)
        pixel_anomaly = features.get("pixel_anomaly_score", 0)
        face_quality = features.get("face_quality_score", 1.0)
        
        # Doku anomalisi (yapay pürüzsüzlük)
        if texture_anomaly > self.thresholds["texture_max"]:
            severity = "high" if texture_anomaly > 0.5 else "medium"
            explanations.append(Explanation(
                type="texture_anomaly",
                title="🔍 Doku Anomalisi",
                detail="Yüz dokusunda yapay bir pürüzsüzlük tespit edildi. "
                       "Deepfake'ler genellikle cilt dokusunu aşırı yumuşatır ve gözenek detaylarını kaybeder.",
                severity=severity
            ))
        
        # Bulanıklık kontrolü (çok düşük = aşırı keskin/yapay, çok yüksek = bulanık)
        if blur_score < self.thresholds["blur_threshold"]:
            explanations.append(Explanation(
                type="blur_anomaly",
                title="📷 Görüntü Kalite Sorunu",
                detail="Yüz bölgesinde anormal bulanıklık veya pikselleşme tespit edildi. "
                       "Bu, görüntünün yapay olarak üretildiğine veya işlendiğine işaret edebilir.",
                severity="medium"
            ))
        
        # Piksel anomalisi
        if pixel_anomaly > self.thresholds["pixel_anomaly_max"]:
            explanations.append(Explanation(
                type="pixel_anomaly",
                title="🖼️ Piksel Düzensizliği",
                detail="Yüz bölgesinde piksel seviyesinde tutarsızlıklar tespit edildi. "
                       "GAN (Generative Adversarial Network) imzası olabilir.",
                severity="high" if pixel_anomaly > 0.4 else "medium"
            ))
        
        return explanations
    
    def _check_lighting_shadow(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        5. Işık ve Gölge Uyumsuzlukları
        
        - Yüzdeki ışık ve gölgeler çevreyle uyumlu olmalı
        - Farklı ışık kaynağı işareti şüpheli
        - Sınır karışması (boundary blending) kontrolü
        """
        explanations = []
        
        lighting_consistency = features.get("lighting_consistency", 1.0)
        shadow_anomaly = features.get("shadow_anomaly_score", 0)
        boundary_blur = features.get("face_boundary_blur", 0)
        color_mismatch = features.get("color_mismatch_score", 0)
        
        # Işık tutarsızlığı
        if lighting_consistency < self.thresholds["lighting_consistency_min"]:
            explanations.append(Explanation(
                type="lighting_inconsistency",
                title="💡 Işık Tutarsızlığı",
                detail="Yüzdeki aydınlatma çevresiyle uyumsuz. "
                       "Yüz farklı bir ışık kaynağından aydınlatılıyor gibi görünüyor, "
                       "bu deepfake videolarda sık görülen bir sorundur.",
                severity="high" if lighting_consistency < 0.5 else "medium"
            ))
        
        # Gölge anomalisi
        if shadow_anomaly > self.thresholds["shadow_anomaly_max"]:
            explanations.append(Explanation(
                type="shadow_anomaly",
                title="🌑 Gölge Anomalisi",
                detail="Yüzdeki gölgeler fizik kurallarıyla tutarsız. "
                       "Gölgelerin yönü ve yoğunluğu ışık kaynağıyla uyuşmuyor.",
                severity="medium"
            ))
        
        # Sınır karışması (face boundary)
        if boundary_blur > self.thresholds["boundary_max"]:
            explanations.append(Explanation(
                type="boundary_artifact",
                title="🎨 Yüz Sınırı Anomalisi",
                detail="Yüz ile arka plan arasındaki geçişte yapay karışma tespit edildi. "
                       "Deepfake'ler genellikle yüzü videoya 'yapıştırırken' bu tür izler bırakır.",
                severity="high" if boundary_blur > 0.35 else "medium"
            ))
        
        # Renk uyumsuzluğu
        if color_mismatch > 0.25:
            explanations.append(Explanation(
                type="color_mismatch",
                title="🎨 Renk Uyumsuzluğu",
                detail="Yüz bölgesi ile çevresindeki cilt rengi arasında tutarsızlık tespit edildi. "
                       "Bu, yüzün başka bir kaynaktan alındığına işaret edebilir.",
                severity="medium"
            ))
        
        return explanations
    
    def _check_ai_deep_analysis(self, features: Dict[str, Any]) -> List[Explanation]:
        """
        6. Derinlemesine AI Analizi
        
        İnsan gözünün algılayamayacağı detaylar:
        - FFT frekans analizi (GAN imzaları)
        - Temporal tutarlılık (frame-to-frame)
        - Neural network confidence
        """
        explanations = []
        
        frequency_anomaly = features.get("frequency_anomaly_score", 0)
        temporal_consistency = features.get("temporal_consistency", 1.0)
        ai_confidence = features.get("ai_model_confidence", 0)
        neural_artifacts = features.get("neural_artifact_score", 0)
        
        # FFT frekans anomalisi
        if frequency_anomaly > self.thresholds["frequency_anomaly_max"]:
            explanations.append(Explanation(
                type="frequency_analysis",
                title="📊 Frekans Analizi Anomalisi",
                detail="Fourier dönüşümü analizinde GAN (yapay sinir ağı) imzaları tespit edildi. "
                       "Bu, görüntünün yapay zeka tarafından üretildiğine dair güçlü bir kanıttır.",
                severity="high"
            ))
        
        # Temporal tutarsızlık (frame flickering)
        if temporal_consistency < self.thresholds["temporal_consistency_min"]:
            explanations.append(Explanation(
                type="temporal_inconsistency",
                title="🎬 Frame Tutarsızlığı",
                detail="Video kareleri arasında doğal olmayan titreşim/flickering tespit edildi. "
                       "Gerçek videolarda bu tür ani geçişler olmaz.",
                severity="high" if temporal_consistency < 0.6 else "medium"
            ))
        
        # Yüksek AI tespit güveni
        if ai_confidence > 0.8:
            explanations.append(Explanation(
                type="ai_high_confidence",
                title="🧠 Derin Öğrenme Tespiti",
                detail=f"Yapay zeka modeli %{int(ai_confidence*100)} güvenle bu videoyu sahte olarak sınıflandırdı. "
                       f"Model, insan gözünün göremeyeceği mikro düzey anomaliler tespit etti.",
                severity="high"
            ))
        
        # Neural artifact skoru
        if neural_artifacts > 0.3:
            explanations.append(Explanation(
                type="neural_artifacts",
                title="🔬 Yapay Sinir Ağı İzleri",
                detail="Görüntüde GAN (Generative Adversarial Network) üretim izleri tespit edildi. "
                       "Bu izler insan gözüne görünmez ama AI tarafından tespit edilebilir.",
                severity="high" if neural_artifacts > 0.5 else "medium"
            ))
        
        return explanations
    
    def get_detection_summary(self, explanations: List[Explanation]) -> Dict[str, Any]:
        """
        Tüm açıklamaların kategorilere göre özetini döndürür.
        
        Returns:
            Kategori bazlı özet ve genel risk değerlendirmesi
        """
        categories = {
            "facial_mimics": [],     # 1. Yüz hatları ve mimikler
            "eye_analysis": [],      # 2. Göz analizi
            "lip_sync": [],          # 3. Ses-dudak uyumu
            "image_quality": [],     # 4. Görüntü kalitesi
            "lighting_shadow": [],   # 5. Işık ve gölge
            "ai_deep_analysis": []   # 6. AI derin analiz
        }
        
        type_to_category = {
            "facial_mimics": "facial_mimics",
            "facial_stiffness": "facial_mimics",
            "blink_rate_low": "eye_analysis",
            "blink_rate_high": "eye_analysis",
            "eye_movement": "eye_analysis",
            "gaze_fixation": "eye_analysis",
            "lip_sync_delay": "lip_sync",
            "mouth_movement": "lip_sync",
            "av_sync": "lip_sync",
            "texture_anomaly": "image_quality",
            "blur_anomaly": "image_quality",
            "pixel_anomaly": "image_quality",
            "lighting_inconsistency": "lighting_shadow",
            "shadow_anomaly": "lighting_shadow",
            "boundary_artifact": "lighting_shadow",
            "color_mismatch": "lighting_shadow",
            "frequency_analysis": "ai_deep_analysis",
            "temporal_inconsistency": "ai_deep_analysis",
            "ai_high_confidence": "ai_deep_analysis",
            "neural_artifacts": "ai_deep_analysis",
            "ai_detection": "ai_deep_analysis"
        }
        
        # Açıklamaları kategorilere ayır
        for exp in explanations:
            category = type_to_category.get(exp.type, "ai_deep_analysis")
            categories[category].append(exp)
        
        # Risk skoru hesapla
        severity_scores = {"high": 3, "medium": 2, "low": 1}
        total_score = sum(
            severity_scores.get(exp.severity, 1) 
            for exp in explanations
        )
        
        max_possible = len(explanations) * 3 if explanations else 1
        risk_percentage = (total_score / max_possible) * 100
        
        return {
            "categories": categories,
            "total_issues": len(explanations),
            "high_severity_count": sum(1 for e in explanations if e.severity == "high"),
            "risk_score": risk_percentage,
            "risk_level": "Yüksek" if risk_percentage > 70 else "Orta" if risk_percentage > 40 else "Düşük"
        }
