plugins {
    id("com.android.application")
}

android {
    namespace = "com.researchlogger.phone"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.researchlogger"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
}

dependencies {
    implementation("com.google.android.gms:play-services-wearable:19.0.0")
    implementation("com.github.polarofficial:polar-ble-sdk:6.4.0")
    implementation("io.reactivex.rxjava3:rxjava:3.1.8")

    testImplementation("junit:junit:4.13.2")
}
