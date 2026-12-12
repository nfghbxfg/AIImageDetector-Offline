plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.aidetector.offline"
    compileSdk = 34
    buildToolsVersion = "34.0.0"

    defaultConfig {
        applicationId = "com.aidetector.offline"
        minSdk = 26
        targetSdk = 34
        versionCode = 10
        versionName = "1.8"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }

    // 签名可选：仅当 app/keystore/release.jks 存在时用发布密钥签名；
    // 否则使用 Android 默认 debug 签名，保证 clone 后可直接 assembleRelease。
    // 私钥不随源码发布。需要同签名覆盖安装时，自行放置 release.jks 并设置环境变量：
    //   AIDETECTOR_STORE_PASSWORD / AIDETECTOR_KEY_ALIAS / AIDETECTOR_KEY_PASSWORD
    signingConfigs {
        create("release") {
            val ks = file("keystore/release.jks")
            if (ks.exists()) {
                storeFile = ks
                storePassword = System.getenv("AIDETECTOR_STORE_PASSWORD") ?: "aidetector"
                keyAlias = System.getenv("AIDETECTOR_KEY_ALIAS") ?: "aidetector"
                keyPassword = System.getenv("AIDETECTOR_KEY_PASSWORD") ?: "aidetector"
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (file("keystore/release.jks").exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    buildFeatures { compose = true }

    androidResources {
        noCompress += listOf("onnx", "json")
    }

    packaging {
        resources.excludes += setOf("/META-INF/{AL2.0,LGPL2.1}", "/META-INF/DEPENDENCIES")
        jniLibs { useLegacyPackaging = false }
    }

    splits { abi { isEnable = false } }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.navigation:navigation-compose:2.8.3")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    testImplementation("junit:junit:4.13.2")
    debugImplementation("androidx.compose.ui:ui-tooling")
}
