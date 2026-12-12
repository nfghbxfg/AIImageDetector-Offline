plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.aidetector.offline"
    compileSdk = 34

    defaultConfig {
        applicationId = "com.aidetector.offline"
        minSdk = 26
        targetSdk = 34
        versionCode = 22
        versionName = "2.1.1"
        ndk { abiFilters += listOf("arm64-v8a", "armeabi-v7a") }
    }

    // 签名可选，且仓库不内置任何口令：
    //   仅当 app/keystore/release.jks 存在、且设置了 AIDETECTOR_STORE_PASSWORD 时，
    //   才使用发布密钥；否则回退到 debug 签名（可安装，但无法覆盖已发布版本）。
    //   AIDETECTOR_KEY_ALIAS 缺省为 aidetector；AIDETECTOR_KEY_PASSWORD 缺省与 store 口令相同。
    val releaseKeystore = file("keystore/release.jks")
    val storePwd = System.getenv("AIDETECTOR_STORE_PASSWORD")
    val keyPwd = System.getenv("AIDETECTOR_KEY_PASSWORD") ?: storePwd
    val keyAliasEnv = System.getenv("AIDETECTOR_KEY_ALIAS") ?: "aidetector"
    val canSignRelease = releaseKeystore.exists() && !storePwd.isNullOrBlank()

    signingConfigs {
        if (canSignRelease) {
            create("release") {
                storeFile = releaseKeystore
                storePassword = storePwd.orEmpty()
                keyAlias = keyAliasEnv
                keyPassword = keyPwd.orEmpty()
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            if (canSignRelease) {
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
